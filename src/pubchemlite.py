"""PubChemLite for Exposomics (Zenodo 22953038, CC BY 4.0) as extra Channel 2 candidates, for the go/no-go
analysis of docs/research/2026-10-02-pubchem-reopen.md. numpy/pandas only (RDKit work is in the build script).

The extra structures are APPENDED after the pool's rows, sorted by mass among themselves, so the pool's own row
indices -- and therefore notebook 05's stored evidence (`MoleculeEvidence.candidates`) -- stay valid; the extra
rows of a window are found by `tail_window` and added by `extend_evidence`."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.channel2 import MoleculeEvidence
from src.pool import CandidatePool

COLUMNS = {"FirstBlock": "inchikey14", "SMILES": "smiles", "MonoisotopicMass": "mass"}


def read_pubchemlite(path: Path) -> pd.DataFrame:
    """inchikey14 (PubChem's InChIKey first block), smiles, mass (PubChem monoisotopic mass)."""
    frame = pd.read_csv(path, usecols=list(COLUMNS)).rename(columns=COLUMNS)
    return frame.dropna(subset=["inchikey14", "smiles", "mass"]).reset_index(drop=True)


def near_any(masses, targets, ppm: float) -> np.ndarray:
    """True where a mass lies within +-ppm (of the target, as `pool.window`) of at least one target."""
    masses = np.asarray(masses, dtype=np.float64)
    targets = np.sort(np.asarray(targets, dtype=np.float64))
    out = np.zeros(len(masses), dtype=bool)
    if len(targets) == 0:
        return out
    # the nearest target below and above each mass decide it (tolerance grows with the target, so check both)
    pos = np.searchsorted(targets, masses)
    for cand in (np.clip(pos - 1, 0, len(targets) - 1), np.clip(pos, 0, len(targets) - 1)):
        t = targets[cand]
        out |= np.abs(masses - t) <= t * ppm / 1e6
    return out


def append_rows(pool: CandidatePool, frame: pd.DataFrame, fingerprints: np.ndarray) -> CandidatePool:
    """`pool` + the rows of `frame` (inchikey14, smiles, neutral_mass, source) after it. `frame` must be sorted by
    neutral_mass and hold no key already in the pool; `fingerprints` are its packed Morgan-2048 rows."""
    masses = frame["neutral_mass"].to_numpy(dtype=np.float64)
    if np.any(np.diff(masses) < 0):
        raise ValueError("extra rows must be sorted by neutral_mass")
    if any(key in pool.row_of for key in frame["inchikey14"]):
        raise ValueError("extra rows repeat a pool key")
    return CandidatePool(
        inchikey14=np.concatenate([pool.inchikey14, frame["inchikey14"].to_numpy(dtype=object)]),
        smiles=np.concatenate([pool.smiles, frame["smiles"].to_numpy(dtype=object)]),
        neutral_mass=np.concatenate([pool.neutral_mass, masses]),
        source=np.concatenate([pool.source, frame["source"].to_numpy(dtype=object)]),
        fingerprints=np.concatenate([np.asarray(pool.fingerprints), np.asarray(fingerprints, dtype=np.uint8)]),
    )


def tail_window(pool: CandidatePool, n_base: int, target_mass: float, ppm: float) -> np.ndarray:
    """Rows >= n_base (the appended, mass-sorted tail) within ppm of target_mass, same rule as `pool.window`."""
    tail = pool.neutral_mass[n_base:]
    tol = target_mass * ppm / 1e6
    lo = np.searchsorted(tail, target_mass - tol, side="left")
    hi = np.searchsorted(tail, target_mass + tol, side="right")
    return np.arange(n_base + lo, n_base + hi, dtype=np.int64)


def extend_evidence(evidence: MoleculeEvidence, pool: CandidatePool, n_base: int, ppm: float) -> MoleculeEvidence:
    """The same evidence with the tail's window rows added to its candidates (analogs unchanged)."""
    if np.isnan(evidence.target_mass):
        return evidence
    extra = tail_window(pool, n_base, evidence.target_mass, ppm)
    return MoleculeEvidence(evidence.target_mass, np.concatenate([np.asarray(evidence.candidates, dtype=np.int64), extra]),
                            evidence.analog_rows, evidence.analog_sims)


def net_per_molecule(delta_class2, delta_class1, s2: float, t2: float, rr_recovered: float, p_class1: float) -> np.ndarray:
    """Pre-registered net effect per report-A molecule: (1 - p1) * [(1 - s2 - t2) * dA2 + s2 * RR_rec] + p1 * dA1.
    s2 = Class-2 share outside our pool and inside PubChemLite (recovered), t2 = outside both (RR 0 either way)."""
    d2 = np.asarray(delta_class2, dtype=np.float64)
    d1 = np.asarray(delta_class1, dtype=np.float64)
    return (1 - p_class1) * ((1 - s2 - t2) * d2 + s2 * rr_recovered) + p_class1 * d1
