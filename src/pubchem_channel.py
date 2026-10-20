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
    pop_weight: float = 0.0
    """> 0: order by `z(f . z) + pop_weight * pop` (docs/research/2026-10-20-pubchem-channel-popularity-sheet.md;
    pop = PubChem popularity of the tier row, scripts/build_tier_popularity.py). 0 = order by `f . z` alone."""
    pop_union: int = 200
    """With `pop_weight` > 0, the `pop_union` most popular structures of a large window join the `n_pass1` shortlist."""


class PubChemTier:
    """The mass-sorted tier, memory-mapped; `pop_path` = its row-aligned popularity (tier_pop.npy), optional."""

    def __init__(self, directory: Path, pop_path: Path | None = None):
        directory = Path(directory)
        self.mass = np.load(directory / "pc_mass.npy", mmap_mode="r")
        self.off = np.load(directory / "pc_off.npy", mmap_mode="r")
        self.blob = np.memmap(directory / "pc_smiles.bin", dtype=np.uint8, mode="r")
        self.pop = None if pop_path is None else np.load(pop_path, mmap_mode="r")
        if self.pop is not None and len(self.pop) != len(self.mass):
            raise ValueError(f"popularity has {len(self.pop):,} rows, the tier {len(self.mass):,}")

    def __len__(self) -> int:
        return len(self.mass)

    def rows(self, target_mass: float, ppm: float) -> tuple[int, int]:
        """[lo, hi) of the rows within `ppm` of `target_mass` (same rule as `pool.window`)."""
        if np.isnan(target_mass):
            return 0, 0
        tol = target_mass * ppm / 1e6
        lo = int(np.searchsorted(self.mass, target_mass - tol, side="left"))
        hi = int(np.searchsorted(self.mass, target_mass + tol, side="right"))
        return lo, max(lo, hi)

    def window(self, target_mass: float, ppm: float) -> list[str]:
        """SMILES within `ppm` of `target_mass` (same rule as `pool.window`)."""
        lo, hi = self.rows(target_mass, ppm)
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


def walk(smiles: list, scores: np.ndarray, n_keep: int, skip_keys=frozenset(), stored=None) -> list:
    """[(key, smiles, score)] best first by `scores`, one per InChIKey first block, none in `skip_keys`, at most
    `n_keep`; the score recorded is `stored` (default `scores`)."""
    out, seen = [], set(skip_keys)
    stored = scores if stored is None else stored
    for i in np.argsort(-np.asarray(scores), kind="stable"):
        if not np.isfinite(scores[i]):
            break
        key = plain_key(smiles[i])
        if key is None or key in seen:
            continue
        seen.add(key)
        out.append((key, smiles[i], float(stored[i])))
        if len(out) >= n_keep:
            break
    return out


def with_popularity(scores: np.ndarray, pop: np.ndarray, weight: float) -> np.ndarray:
    """`z(scores) + weight * pop`, z over the finite scores of the molecule; non-finite scores stay -inf."""
    scores = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(scores)
    out = np.full(len(scores), -np.inf)
    if finite.any():
        sd = scores[finite].std()
        out[finite] = (scores[finite] - scores[finite].mean()) / (sd if sd > 0 else 1.0)
        out[finite] += weight * np.asarray(pop, dtype=np.float64)[finite]
    return out


def rank_window(smiles: list, z: np.ndarray, bits: np.ndarray, params: PubChemParams, skip_keys=frozenset(),
                pop=None) -> list:
    """The molecule's PubChem-only list: `walk` over the window's `f . z` (two passes for large windows), or over
    `with_popularity` when `params.pop_weight` > 0 (`pop` = the window's popularity, aligned with `smiles`)."""
    if not smiles:
        return []
    use_pop = params.pop_weight > 0
    if use_pop and (pop is None or len(pop) != len(smiles)):
        raise ValueError("pop_weight > 0 needs the window's popularity")
    z = np.asarray(z, dtype=np.float32)
    keep = np.arange(len(smiles))
    if len(smiles) > params.n_pass1:
        first = pass1_scores(smiles, z, bits)
        keep = np.argsort(-first, kind="stable")[: params.n_pass1]
        keep = keep[np.isfinite(first[keep])]
        if use_pop:
            popular = np.argsort(-np.asarray(pop, dtype=np.float64), kind="stable")[: params.pop_union]
            keep = np.concatenate([keep, popular[~np.isin(popular, keep)]])
        smiles = [smiles[i] for i in keep]
    fps, ok = selected_fingerprints(smiles, bits)
    scores = np.where(ok, fps.astype(np.float32) @ z, -np.inf)
    if use_pop:
        order = with_popularity(scores, np.asarray(pop)[keep], params.pop_weight)
        return walk(smiles, order, params.n_keep, skip_keys, stored=scores)
    return walk(smiles, scores, params.n_keep, skip_keys)


_WORKER = {}


def _init_worker(tier_dir, bits, params, pop_path=None):
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    _WORKER.update(tier=PubChemTier(tier_dir, pop_path), bits=np.asarray(bits), params=params)


def _one(task):
    molecule_id, target_mass, z, skip_keys = task
    tier, params = _WORKER["tier"], _WORKER["params"]
    smiles = tier.window(target_mass, params.ppm_window)
    pop = None
    if params.pop_weight > 0:
        lo, hi = tier.rows(target_mass, params.ppm_window)
        pop = np.asarray(tier.pop[lo:hi], dtype=np.float32)
    return molecule_id, len(smiles), rank_window(smiles, z, _WORKER["bits"], params, skip_keys, pop)


def pubchem_lists(tasks: list, tier_dir: Path, bits: np.ndarray, params: PubChemParams, workers: int = 4, log=print,
                  pop_path: Path | None = None) -> dict:
    """{molecule_id: [(key, smiles, f.z), ...]} for tasks = [(molecule_id, target_mass, z, skip_keys)]; `pop_path`
    (tier_pop.npy) is required when `params.pop_weight` > 0."""
    import multiprocessing as mp

    if params.pop_weight > 0 and (pop_path is None or not Path(pop_path).exists()):
        raise FileNotFoundError(f"pop_weight = {params.pop_weight} needs the tier popularity; got {pop_path}")
    out, sizes = {}, []
    if workers <= 1:
        _init_worker(tier_dir, bits, params, pop_path)
        results = map(_one, tasks)
    else:
        # fork where it exists: a spawned worker would re-run an unguarded notebook script from the top
        context = mp.get_context("spawn" if sys.platform == "win32" else "fork")
        pool = context.Pool(workers, initializer=_init_worker, initargs=(tier_dir, bits, params, pop_path))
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
