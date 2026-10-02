"""FPNet input encoding and the on-disk spectra store (FPNet spec, Section 2).

Peak preparation, adduct and instrument vocabularies follow the public 0.339
notebook's FPNet exactly (so its weights accept our inputs for the reference
submission), except that `prep_peaks` is linear: the public version rebuilds a
set inside a list comprehension, quadratic on 3,000+ peak spectra. The store
keeps 128 peaks per train row (float32 m/z, float16 intensity) as memory-maps,
~2 GB for 2.5M rows, so training never holds train's spectral columns (6 GB).
"""
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.fpnet_data import FPNET_DIR

MAX_PEAKS = 128
DEFAULT_CE = 25.0
MAX_TRAIN_MERGE = 4
"""Training merges 2-4 spectra (`fpnet_train.merged_batch_arrays`): v2's merged inputs cap `n_merged` here."""
ADDUCT_LIST = ["[M+H]+", "[M+NH4]+", "[M+Na]+", "[M+K]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M]+",
               "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+C2H4O2-H]-", "[M+Cl]-", "[M]-",
               "[M+2H]2+", "[M-2H]-", "[2M+H]+", "[2M+Na]+", "[2M+NH4]+", "[2M-H]-", "[2M+K]+",
               "[2M+CH2O2-H]-", "[2M+C2H4O2-H]-", "[2M+Na-2H]-", "[M+Na-2H]-", "[M-H2O]+", "<unk>"]
ADDUCT_IX = {a: i for i, a in enumerate(ADDUCT_LIST)}
INSTR_LIST = ["timsTOF", "Orbitrap", "QTOF", "IT", "other"]
STORE_DIR = FPNET_DIR / "store"
STORE_COLUMNS = ["inchikey14", "ingest_lib", "precursor_mz", "adduct", "instrument_type", "ionization_mode",
                 "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]


def instr_family(s) -> int:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return 4
    t = str(s).lower()
    if "timstof" in t:
        return 0
    if any(k in t for k in ("orbitrap", "qft", "ftms", "hybrid ft", "itft", "exactive")):
        return 1
    if "tof" in t:
        return 2
    if "trap" in t or "qq" in t:
        return 3
    return 4


def prep_peaks(mz, intensity, precursor_mz, max_peaks=MAX_PEAKS, floor=1e-3, win=50.0, per_win=8):
    mz = np.asarray(mz if mz is not None else [], dtype=np.float64)
    it = np.asarray(intensity if intensity is not None else [], dtype=np.float64)
    empty = (np.zeros(0, np.float32), np.zeros(0, np.float32))
    keep = mz <= precursor_mz + 1.5
    mz, it = mz[keep], it[keep]
    if len(mz) == 0 or it.max() <= 0:
        return empty
    keep = it >= floor * it.max()
    mz, it = mz[keep], it[keep]
    if len(mz) > max_peaks:
        order = np.argsort(-it, kind="stable")
        bucket = (mz // win).astype(np.int64)
        taken, chosen = {}, []
        for i in order:
            c = taken.get(bucket[i], 0)
            if c < per_win:
                taken[bucket[i]] = c + 1
                chosen.append(i)
        chosen = np.array(chosen, dtype=np.int64)
        if len(chosen) > max_peaks:
            chosen = chosen[np.argsort(-it[chosen], kind="stable")[:max_peaks]]
        elif len(chosen) < max_peaks:
            picked = set(chosen.tolist())
            rest = np.array([i for i in order if i not in picked], dtype=np.int64)
            chosen = np.concatenate([chosen, rest[: max_peaks - len(chosen)]])
        mz, it = mz[chosen], it[chosen]
    o = np.argsort(mz, kind="stable")
    mz, it = mz[o], it[o]
    return mz.astype(np.float32), np.sqrt(it / it.max()).astype(np.float32)


def collision_energy(value) -> float:
    if value is None:
        return DEFAULT_CE
    arr = np.atleast_1d(np.asarray(value, dtype=np.float64))
    arr = arr[~np.isnan(arr)]
    return float(arr.mean()) if len(arr) else DEFAULT_CE


def polarity(mode, adduct) -> float:
    if isinstance(mode, str) and mode:
        return 1.0 if mode.lower().startswith("pos") else -1.0
    return -1.0 if isinstance(adduct, str) and adduct.endswith("-") else 1.0


@dataclass
class EncodedSpectra:
    mz: np.ndarray
    intensity: np.ndarray
    n_peaks: np.ndarray
    precursor_mz: np.ndarray
    adduct: np.ndarray
    instrument: np.ndarray
    collision_energy: np.ndarray
    polarity: np.ndarray
    ce_known: np.ndarray
    """1 when the row's collision energy was given (`collision_energy` is otherwise DEFAULT_CE); FPNet v2 input."""
    n_merged: np.ndarray
    """Number of spectra fused into the input (1 for a single spectrum); FPNet v2 input."""

    def __len__(self) -> int:
        return len(self.n_peaks)


FIELD_TYPES = {"mz": (np.float32, ("peaks",)), "intensity": (np.float16, ("peaks",)), "n_peaks": (np.uint8, ()),
               "precursor_mz": (np.float32, ()), "adduct": (np.int16, ()), "instrument": (np.int8, ()),
               "collision_energy": (np.float32, ()), "polarity": (np.float32, ()), "ce_known": (np.float32, ()),
               "n_merged": (np.uint8, ())}
V2_DEFAULTS = {"ce_known": 1.0, "n_merged": 1}
"""Fields older stores lack: every row read as one spectrum with a known energy (v1 models ignore both)."""


def _shape(shape, max_peaks: int) -> tuple:
    return tuple(max_peaks if dim == "peaks" else dim for dim in shape)


def _empty(n: int, max_peaks: int = MAX_PEAKS) -> EncodedSpectra:
    out = EncodedSpectra(**{name: np.zeros((n,) + _shape(shape, max_peaks), dtype=dt)
                            for name, (dt, shape) in FIELD_TYPES.items()})
    out.n_merged[:] = 1
    return out


def ce_known(value) -> float:
    if value is None:
        return 0.0
    arr = np.atleast_1d(np.asarray(value, dtype=np.float64))
    return float((~np.isnan(arr)).any())


def encode_rows(df: pd.DataFrame, max_peaks: int = MAX_PEAKS) -> EncodedSpectra:
    """`max_peaks`: the model's peak budget (128 for v1 checkpoints, 160 for v2)."""
    n = len(df)
    out = _empty(n, max_peaks)
    column = lambda name: df[name].to_numpy() if name in df.columns else np.full(n, None, dtype=object)  # noqa: E731
    for i, (mz, it, prec, add, ins, mode, ce) in enumerate(zip(
        column("ms2_mzs"), column("ms2_normalized_intensities"), df["precursor_mz"].to_numpy(dtype=np.float64),
        column("adduct"), column("instrument_type"), column("ionization_mode"), column("collision_energy_ev"),
    )):
        peaks_mz, peaks_it = prep_peaks(mz, it, float(prec), max_peaks=max_peaks)
        k = len(peaks_mz)
        out.mz[i, :k], out.intensity[i, :k], out.n_peaks[i] = peaks_mz, peaks_it, k
        out.precursor_mz[i] = prec
        out.adduct[i] = ADDUCT_IX.get(add, ADDUCT_IX["<unk>"])
        out.instrument[i] = instr_family(ins)
        out.collision_energy[i] = collision_energy(ce)
        out.ce_known[i] = ce_known(ce)
        out.polarity[i] = polarity(mode, add)
    return out


def merge_peaks(peak_lists) -> tuple[np.ndarray, np.ndarray]:
    """Several spectra fused into one peak list, as the public notebook's `_merge_peaks`: each
    spectrum scaled to its own maximum, concatenated, sorted by m/z, and peaks closer than 0.005
    fused keeping the stronger one. Feed the result to `prep_peaks` (FPNet merged view)."""
    mzs, its = [], []
    for mz, it in peak_lists:
        mz = np.asarray(mz if mz is not None else [], dtype=np.float64)
        it = np.asarray(it if it is not None else [], dtype=np.float64)
        if len(mz):
            mzs.append(mz)
            its.append(it / max(float(it.max()), 1e-9))
    if not mzs:
        return np.zeros(0), np.zeros(0)
    mz, it = np.concatenate(mzs), np.concatenate(its)
    order = np.argsort(mz, kind="stable")
    mz, it = mz[order], it[order]
    keep = np.ones(len(mz), bool)
    for j in range(1, len(mz)):
        if mz[j] - mz[j - 1] < 0.005:
            if it[j] >= it[j - 1]:
                keep[j - 1] = False
            else:
                keep[j] = False
    return mz[keep], it[keep]


def encode_merged(df: pd.DataFrame, molecule_col: str = "molecule_id",
                  max_peaks: int = MAX_PEAKS, merged_ce: bool = False) -> tuple[EncodedSpectra, np.ndarray]:
    """One encoded input per molecule from all its spectra merged (`merge_peaks` then `prep_peaks`),
    with the public notebook's metadata for its merged model: median precursor, the first row's
    adduct and instrument, collision energy 25 and the mean polarity. Molecules in order of first
    appearance; returns (encoded, molecule ids). `n_merged` = the molecule's spectra; `merged_ce` (FPNet v2): the
    energy is the mean of the known ones (`ce_known` 1), else DEFAULT_CE with `ce_known` 0 (v1 always)."""
    groups = df.groupby(df[molecule_col].to_numpy(dtype=object), sort=False).indices
    ids = np.array(list(groups), dtype=object)
    out = _empty(len(ids), max_peaks)
    for i, key in enumerate(ids):
        sub = df.iloc[groups[key]]
        prec = float(np.median(sub["precursor_mz"].to_numpy(dtype=np.float64)))
        fused_mz, fused_it = merge_peaks(zip(sub["ms2_mzs"], sub["ms2_normalized_intensities"]))
        peaks_mz, peaks_it = prep_peaks(fused_mz, fused_it, prec, max_peaks=max_peaks)
        k = len(peaks_mz)
        out.mz[i, :k], out.intensity[i, :k], out.n_peaks[i] = peaks_mz, peaks_it, k
        first = sub.iloc[0]
        out.precursor_mz[i] = prec
        out.adduct[i] = ADDUCT_IX.get(first["adduct"], ADDUCT_IX["<unk>"])
        out.instrument[i] = instr_family(first["instrument_type"] if "instrument_type" in sub.columns else None)
        out.collision_energy[i] = DEFAULT_CE
        if merged_ce and "collision_energy_ev" in sub.columns:
            known = [collision_energy(v) for v in sub["collision_energy_ev"] if ce_known(v)]
            if known:
                out.collision_energy[i], out.ce_known[i] = float(np.mean(known)), 1.0
        out.n_merged[i] = min(len(sub), MAX_TRAIN_MERGE if merged_ce else 255)
        modes = sub["ionization_mode"] if "ionization_mode" in sub.columns else [None] * len(sub)
        out.polarity[i] = float(np.mean([polarity(m, a) for m, a in zip(modes, sub["adduct"])]))
    return out, ids


def build_store(train_path, out_dir: Path, log=print, max_peaks: int = MAX_PEAKS) -> int:
    """Encode every row once, one parquet row group at a time. `train_path` may be a list of parquet files
    (e.g. train then ISDB): they are appended in order, so the first file keeps its row indices."""
    paths = [Path(p) for p in (train_path if isinstance(train_path, (list, tuple)) else [train_path])]
    files = [pq.ParquetFile(p) for p in paths]
    n = sum(f.metadata.num_rows for f in files)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {name: np.lib.format.open_memmap(out_dir / f"{name}.npy", mode="w+", dtype=dt,
                                              shape=(n,) + _shape(shape, max_peaks))
              for name, (dt, shape) in FIELD_TYPES.items()}
    keys, libs, start = [], [], 0
    for path, parquet_file in zip(paths, files):
        available = set(parquet_file.schema_arrow.names)
        for group in range(parquet_file.metadata.num_row_groups):
            frame = parquet_file.read_row_group(group, columns=[c for c in STORE_COLUMNS if c in available]).to_pandas()
            encoded = encode_rows(frame, max_peaks)
            stop = start + len(frame)
            for name in FIELD_TYPES:
                arrays[name][start:stop] = getattr(encoded, name)
            keys.append(frame["inchikey14"].to_numpy(dtype=object))
            libs.append(frame["ingest_lib"].to_numpy(dtype=object))
            start = stop
            del frame, encoded
            pa.default_memory_pool().release_unused()
            log(f"{path.name} row group {group + 1}/{parquet_file.metadata.num_row_groups}: {stop:,}/{n:,} rows")
    for array in arrays.values():
        array.flush()
    del arrays
    pd.DataFrame({"inchikey14": np.concatenate(keys), "ingest_lib": np.concatenate(libs)}).to_parquet(out_dir / "rows.parquet")
    return n


def open_store(directory: Path = STORE_DIR) -> tuple[EncodedSpectra, pd.DataFrame]:
    directory = Path(directory)
    arrays = {}
    for f in fields(EncodedSpectra):
        path = directory / f"{f.name}.npy"
        if path.exists():
            arrays[f.name] = np.load(path, mmap_mode="r")
    n = len(arrays["n_peaks"])
    for name, value in V2_DEFAULTS.items():
        arrays.setdefault(name, np.full(n, value, dtype=FIELD_TYPES[name][0]))
    encoded = EncodedSpectra(**arrays)
    return encoded, pd.read_parquet(directory / "rows.parquet")
