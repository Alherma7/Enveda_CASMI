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

    def __len__(self) -> int:
        return len(self.n_peaks)


FIELD_TYPES = {"mz": (np.float32, (MAX_PEAKS,)), "intensity": (np.float16, (MAX_PEAKS,)), "n_peaks": (np.uint8, ()),
               "precursor_mz": (np.float32, ()), "adduct": (np.int16, ()), "instrument": (np.int8, ()),
               "collision_energy": (np.float32, ()), "polarity": (np.float32, ())}


def _empty(n: int) -> EncodedSpectra:
    return EncodedSpectra(**{name: np.zeros((n,) + shape, dtype=dt) for name, (dt, shape) in FIELD_TYPES.items()})


def encode_rows(df: pd.DataFrame) -> EncodedSpectra:
    n = len(df)
    out = _empty(n)
    column = lambda name: df[name].to_numpy() if name in df.columns else np.full(n, None, dtype=object)  # noqa: E731
    for i, (mz, it, prec, add, ins, mode, ce) in enumerate(zip(
        column("ms2_mzs"), column("ms2_normalized_intensities"), df["precursor_mz"].to_numpy(dtype=np.float64),
        column("adduct"), column("instrument_type"), column("ionization_mode"), column("collision_energy_ev"),
    )):
        peaks_mz, peaks_it = prep_peaks(mz, it, float(prec))
        k = len(peaks_mz)
        out.mz[i, :k], out.intensity[i, :k], out.n_peaks[i] = peaks_mz, peaks_it, k
        out.precursor_mz[i] = prec
        out.adduct[i] = ADDUCT_IX.get(add, ADDUCT_IX["<unk>"])
        out.instrument[i] = instr_family(ins)
        out.collision_energy[i] = collision_energy(ce)
        out.polarity[i] = polarity(mode, add)
    return out


def build_store(train_path: Path, out_dir: Path, log=print) -> int:
    """Encode every train row once, one parquet row group at a time."""
    parquet_file = pq.ParquetFile(train_path)
    n = parquet_file.metadata.num_rows
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {name: np.lib.format.open_memmap(out_dir / f"{name}.npy", mode="w+", dtype=dt, shape=(n,) + shape)
              for name, (dt, shape) in FIELD_TYPES.items()}
    available = set(parquet_file.schema_arrow.names)
    keys, libs, start = [], [], 0
    for group in range(parquet_file.metadata.num_row_groups):
        frame = parquet_file.read_row_group(group, columns=[c for c in STORE_COLUMNS if c in available]).to_pandas()
        encoded = encode_rows(frame)
        stop = start + len(frame)
        for name in FIELD_TYPES:
            arrays[name][start:stop] = getattr(encoded, name)
        keys.append(frame["inchikey14"].to_numpy(dtype=object))
        libs.append(frame["ingest_lib"].to_numpy(dtype=object))
        start = stop
        del frame, encoded
        pa.default_memory_pool().release_unused()
        log(f"row group {group + 1}/{parquet_file.metadata.num_row_groups}: {stop:,}/{n:,} rows")
    for array in arrays.values():
        array.flush()
    del arrays
    pd.DataFrame({"inchikey14": np.concatenate(keys), "ingest_lib": np.concatenate(libs)}).to_parquet(out_dir / "rows.parquet")
    return n


def open_store(directory: Path = STORE_DIR) -> tuple[EncodedSpectra, pd.DataFrame]:
    directory = Path(directory)
    encoded = EncodedSpectra(**{f.name: np.load(directory / f"{f.name}.npy", mmap_mode="r") for f in fields(EncodedSpectra)})
    return encoded, pd.read_parquet(directory / "rows.parquet")
