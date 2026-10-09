"""PubChem-only channel (docs/research/2026-10-03-reach-experiment-sheet.md): structures that are in PubChem but
NOT in the candidate pool, proposed at fixed slots of a molecule's list when the library does not recognise it.

The pool (COCONUT + train) cannot answer a test molecule whose structure it does not hold. Adding all of PubChem
to the pool floods every mass window with same-mass decoys (forum: LB 0.335 -> 0.205), so the PubChem-only
candidates never compete on score: they are ranked among themselves by FPNet's `f . z` and inserted at fixed
positions, which bounds the damage to the pool's own answer (a truth at rank 1 stays at rank 1).

The tier is built offline by `scripts/build_pubchem_tier.py` (mass-sorted SMILES, pool structures removed).
RDKit is needed here at inference: fingerprints are computed on the fly for one mass window at a time.
"""
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SLOTS_GENTLE = (4, 8, 12, 16, 20)
SLOTS_AGGRESSIVE = (2, 4, 6, 8, 10)


@dataclass(frozen=True)
class PubChemParams:
    ppm_window: float = 8.5
    lib_tau: float = 0.8
    """A molecule whose best library score reaches this keeps its list untouched (the library knows it)."""
    rel_threshold: float = float("inf")
    """Best PubChem-only `f . z` minus best pool `f . z` above this -> `slots_aggressive`; inf = always gentle."""
    slots_gentle: tuple = SLOTS_GENTLE
    slots_aggressive: tuple = SLOTS_AGGRESSIVE
    n_pass1: int = 2000
    """Windows larger than this are first cut to the best `n_pass1` by the Morgan radius-2 bits alone."""
    n_keep: int = 12
    """PubChem-only structures kept per molecule (distinct by InChIKey first block), best first."""
    only: bool = False
    """Diagnostic LB probe: every molecule's list is ONLY its PubChem-only structures (library gate ignored, no pool
    candidates, no padding), so the score is the share of the test outside the pool and inside PubChem times how
    well FPNet ranks those molecules. Set `n_keep` to the list length."""


class PubChemTier:
    """The mass-sorted tier, memory-mapped."""

    def __init__(self, directory: Path):
        directory = Path(directory)
        self.mass = np.load(directory / "pc_mass.npy", mmap_mode="r")
        self.off = np.load(directory / "pc_off.npy", mmap_mode="r")
        self.blob = np.memmap(directory / "pc_smiles.bin", dtype=np.uint8, mode="r")

    def __len__(self) -> int:
        return len(self.mass)

    def window(self, target_mass: float, ppm: float) -> list[str]:
        """SMILES within `ppm` of `target_mass` (same rule as `pool.window`)."""
        if np.isnan(target_mass):
            return []
        tol = target_mass * ppm / 1e6
        lo = int(np.searchsorted(self.mass, target_mass - tol, side="left"))
        hi = int(np.searchsorted(self.mass, target_mass + tol, side="right"))
        if hi <= lo:
            return []
        off = np.asarray(self.off[lo:hi + 1]).astype(np.int64)
        raw = bytes(self.blob[off[0]:off[-1]])
        return [raw[a - off[0]:b - off[0]].decode("ascii") for a, b in zip(off[:-1], off[1:])]


def merge_slots(base: list, extra: list, slots, topn: int) -> list:
    """`base` with the items of `extra` (not already in it) placed at the 1-based positions `slots`; when `base`
    runs out the remaining `extra` items follow. Order within each list is kept."""
    seen = set(base)
    extra = [item for item in dict.fromkeys(extra) if item not in seen]
    slots = set(slots)
    out, b, e = [], 0, 0
    for position in range(1, topn + 1):
        if position in slots and e < len(extra):
            out.append(extra[e]); e += 1
        elif b < len(base):
            out.append(base[b]); b += 1
        elif e < len(extra):
            out.append(extra[e]); e += 1
        else:
            break
    return out


def choose_slots(lib_max: float, pc_top: float, pool_best: float, params: PubChemParams):
    """"gentle" / "aggressive" for one molecule, or None when its list stays untouched."""
    if lib_max >= params.lib_tau:
        return None
    if np.isfinite(params.rel_threshold) and (not np.isfinite(pool_best) or pc_top - pool_best > params.rel_threshold):
        return "aggressive"
    return "gentle"


def selected_fingerprints(smiles: list, bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, len(bits)) uint8 fingerprints on FPNet's bit selection and a mask of the SMILES RDKit could parse."""
    from src import fingerprints  # RDKit only here

    out = np.zeros((len(smiles), len(bits)), dtype=np.uint8)
    ok = np.zeros(len(smiles), dtype=bool)
    for i, smi in enumerate(smiles):
        full = fingerprints.full_fingerprint(smi)
        if full is not None:
            out[i], ok[i] = full[bits], True
    return out, ok


def pass1_scores(smiles: list, z: np.ndarray, bits: np.ndarray) -> np.ndarray:
    """Partial `f . z` on the Morgan radius-2 block of the selection (the first 4,096 raw bits); -inf = unparsable."""
    from rdkit import Chem

    from src import fingerprints

    sel = np.flatnonzero(bits < 4096)
    raw, weights = bits[sel], np.asarray(z, dtype=np.float32)[sel]
    out = np.full(len(smiles), -np.inf, dtype=np.float32)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            out[i] = fingerprints._MORGAN2.GetFingerprintAsNumPy(mol)[raw].astype(np.float32) @ weights
    return out


def plain_key(smiles: str):
    """InChIKey first block of a SMILES (the pool's key convention), or None."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol).split("-")[0] or None
    except Exception:
        return None


def walk(smiles: list, scores: np.ndarray, n_keep: int, skip_keys=frozenset()) -> list:
    """[(key, smiles, score)] best first, one per InChIKey first block, none in `skip_keys`, at most `n_keep`."""
    out, seen = [], set(skip_keys)
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        if not np.isfinite(scores[i]):
            break
        key = plain_key(smiles[i])
        if key is None or key in seen:
            continue
        seen.add(key)
        out.append((key, smiles[i], float(scores[i])))
        if len(out) >= n_keep:
            break
    return out


def rank_window(smiles: list, z: np.ndarray, bits: np.ndarray, params: PubChemParams, skip_keys=frozenset()) -> list:
    """The molecule's PubChem-only list: `walk` over the window's `f . z` (two passes for large windows)."""
    if not smiles:
        return []
    z = np.asarray(z, dtype=np.float32)
    if len(smiles) > params.n_pass1:
        first = pass1_scores(smiles, z, bits)
        keep = np.argsort(-first, kind="stable")[: params.n_pass1]
        smiles = [smiles[i] for i in keep if np.isfinite(first[i])]
    fps, ok = selected_fingerprints(smiles, bits)
    scores = np.where(ok, fps.astype(np.float32) @ z, -np.inf)
    return walk(smiles, scores, params.n_keep, skip_keys)


_WORKER = {}


def _init_worker(tier_dir, bits, params):
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    _WORKER.update(tier=PubChemTier(tier_dir), bits=np.asarray(bits), params=params)


def _one(task):
    molecule_id, target_mass, z, skip_keys = task
    smiles = _WORKER["tier"].window(target_mass, _WORKER["params"].ppm_window)
    return molecule_id, len(smiles), rank_window(smiles, z, _WORKER["bits"], _WORKER["params"], skip_keys)


def pubchem_lists(tasks: list, tier_dir: Path, bits: np.ndarray, params: PubChemParams, workers: int = 4, log=print) -> dict:
    """{molecule_id: [(key, smiles, f.z), ...]} for tasks = [(molecule_id, target_mass, z, skip_keys)]."""
    import multiprocessing as mp

    out, sizes = {}, []
    if workers <= 1:
        _init_worker(tier_dir, bits, params)
        results = map(_one, tasks)
    else:
        # fork where it exists: a spawned worker would re-run an unguarded notebook script from the top
        context = mp.get_context("spawn" if sys.platform == "win32" else "fork")
        pool = context.Pool(workers, initializer=_init_worker, initargs=(tier_dir, bits, params))
        results = pool.imap_unordered(_one, tasks, chunksize=1)
    for done, (molecule_id, n_window, listed) in enumerate(results, 1):
        out[molecule_id] = listed
        sizes.append(n_window)
        if done % 50 == 0 or done == len(tasks):
            log(f"pubchem channel: {done}/{len(tasks)} molecules, median window {int(np.median(sizes)):,}")
    if workers > 1:
        pool.close(); pool.join()
    return out


def apply_channel(ranked: dict, lists: dict, lib_max: dict, pool_best: dict, params: PubChemParams, topn: int):
    """(`ranked` with each molecule's PubChem-only keys merged in, {key: smiles} of the inserted structures,
    counts of untouched / gentle / aggressive / empty molecules)."""
    merged, smiles, stats = {}, {}, {"untouched": 0, "gentle": 0, "aggressive": 0, "empty": 0}
    for molecule_id, base in ranked.items():
        listed = lists.get(molecule_id) or []
        if params.only:
            stats["only" if listed else "empty"] = stats.get("only" if listed else "empty", 0) + 1
            merged[molecule_id] = [key for key, _, _ in listed][:topn]
            smiles.update({key: smi for key, smi, _ in listed})
            continue
        if lib_max.get(molecule_id, 0.0) >= params.lib_tau:
            stats["untouched"] += 1
            merged[molecule_id] = base
            continue
        if not listed:
            stats["empty"] += 1
            merged[molecule_id] = base
            continue
        mode = choose_slots(lib_max.get(molecule_id, 0.0), listed[0][2], pool_best.get(molecule_id, float("nan")), params)
        stats[mode] += 1
        slots = params.slots_aggressive if mode == "aggressive" else params.slots_gentle
        merged[molecule_id] = merge_slots(list(base), [key for key, _, _ in listed], slots, topn)
        smiles.update({key: smi for key, smi, _ in listed})
    return merged, smiles, stats
