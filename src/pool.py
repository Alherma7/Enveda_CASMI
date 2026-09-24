"""Channel 2 candidate pool: every structure a test molecule may be
(COCONUT 2.0 + train structures not in COCONUT), sorted by neutral mass,
with packed Morgan-2048 fingerprints for Tanimoto (Channel 2 spec,
Sections 1 and 3.1). Built offline by `scripts/build_pool.py`; this module
is numpy-only so the Kaggle notebook needs no RDKit.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

POOL_DIR = config.DATA_PROCESSED_DIR / "pool"
FP_BYTES = 256
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)


@dataclass
class CandidatePool:
    inchikey14: np.ndarray
    smiles: np.ndarray
    neutral_mass: np.ndarray
    source: np.ndarray
    fingerprints: np.ndarray
    row_of: dict = field(init=False, repr=False)

    def __post_init__(self):
        self.row_of = {key: i for i, key in enumerate(self.inchikey14)}


def save_pool(frame: pd.DataFrame, fingerprints: np.ndarray, directory: Path) -> None:
    """Write `pool.parquet` + `fingerprints.npy`, both sorted by
    `neutral_mass` (stable, so equal masses keep input order)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    order = np.argsort(frame["neutral_mass"].to_numpy(), kind="stable")
    frame.iloc[order].reset_index(drop=True).to_parquet(directory / "pool.parquet")
    np.save(directory / "fingerprints.npy", np.ascontiguousarray(fingerprints[order], dtype=np.uint8))


def load_pool(directory: Path = POOL_DIR) -> CandidatePool:
    directory = Path(directory)
    frame = pd.read_parquet(directory / "pool.parquet", columns=["inchikey14", "smiles", "neutral_mass", "source"])
    return CandidatePool(
        inchikey14=frame["inchikey14"].to_numpy(dtype=object),
        smiles=frame["smiles"].to_numpy(dtype=object),
        neutral_mass=frame["neutral_mass"].to_numpy(dtype=np.float64),
        source=frame["source"].to_numpy(dtype=object),
        fingerprints=np.load(directory / "fingerprints.npy"),
    )


def window(pool: CandidatePool, target_mass: float, ppm: float, exclude: frozenset = frozenset()) -> np.ndarray:
    """Pool rows within `ppm` of `target_mass`, minus any `inchikey14` in
    `exclude` (the harness's pool-membership trap, spec Section 2.2)."""
    tol = target_mass * ppm / 1e6
    lo = np.searchsorted(pool.neutral_mass, target_mass - tol, side="left")
    hi = np.searchsorted(pool.neutral_mass, target_mass + tol, side="right")
    idx = np.arange(lo, hi, dtype=np.int64)
    if exclude and len(idx):
        keep = np.fromiter((key not in exclude for key in pool.inchikey14[idx]), dtype=bool, count=len(idx))
        idx = idx[keep]
    return idx


FPNET_FP_FILE = "fp_fpnet.npy"


def fp_dot(packed: np.ndarray, z: np.ndarray) -> np.ndarray:
    """`f · z` for every row of bit-packed fingerprints (first `len(z)` bits):
    FPNet's Bernoulli log-likelihood up to a per-query constant (FPNet spec,
    Section 3)."""
    z = np.asarray(z, dtype=np.float32)
    if len(packed) == 0:
        return np.zeros(0, dtype=np.float32)
    return np.unpackbits(np.asarray(packed), axis=1, count=len(z)).astype(np.float32) @ z


def load_fpnet_fingerprints(directory: Path = POOL_DIR, name: str = FPNET_FP_FILE) -> np.ndarray:
    return np.load(Path(directory) / name, mmap_mode="r")


def tanimoto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Tanimoto between every row of packed fingerprints `a` and `b`
    (intersection / union of set bits); 0 when both are empty."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    count_a = _POPCOUNT[a].sum(axis=1)
    count_b = _POPCOUNT[b].sum(axis=1)
    inter = _POPCOUNT[a[:, None, :] & b[None, :, :]].sum(axis=2)
    union = count_a[:, None] + count_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1), 0.0)
