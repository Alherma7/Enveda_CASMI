"""FPNet target fingerprint (FPNet spec, Section 2): Morgan r=2 (4,096) +
Morgan r=3 (4,096) + RDKit topological (2,048, maxPath 6) + MACCS (167) =
10,407 bits, with the generators of the public 0.339 notebook, then a bit
selection fitted on training structures only. RDKit is needed only offline
(scripts/build_fpnet_fingerprints.py); scoring uses `pool.fp_dot` (numpy)."""
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
N_FULL = 4096 + 4096 + 2048 + 167
TARGET_BITS = 6930
_MORGAN2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)
_MORGAN3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=4096)
_RDKIT = rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=2048, maxPath=6)


def full_fingerprint(smiles: str) -> np.ndarray | None:
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return np.concatenate(
            [
                _MORGAN2.GetFingerprintAsNumPy(mol).astype(np.uint8),
                _MORGAN3.GetFingerprintAsNumPy(mol).astype(np.uint8),
                _RDKIT.GetFingerprintAsNumPy(mol).astype(np.uint8),
                np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.uint8),
            ]
        )
    except Exception:
        return None


def select_bits(counts, n_structures: int, target: int = TARGET_BITS) -> np.ndarray:
    """Bits set in at least `min_count` training structures and not in all of
    them, with the smallest `min_count` that keeps at most `target` bits
    (ties at the threshold can leave fewer)."""
    counts = np.asarray(counts, dtype=np.int64)
    informative = (counts >= 1) & (counts < n_structures)
    values = np.sort(counts[informative])[::-1]
    if len(values) <= target:
        return np.flatnonzero(informative)
    return np.flatnonzero(informative & (counts >= values[target] + 1))


def bit_counts(packed: np.ndarray, rows: np.ndarray, n_bits: int = N_FULL, chunk: int = 20_000) -> np.ndarray:
    """How many of `rows` set each bit of the bit-packed fingerprints, read
    in chunks (the full pool file is ~0.95 GB). int64 throughout: a uint64
    sum added to int64 counts silently promotes to float64."""
    rows = np.asarray(rows, dtype=np.int64)
    counts = np.zeros(n_bits, dtype=np.int64)
    for lo in range(0, len(rows), chunk):
        counts += np.unpackbits(np.asarray(packed[rows[lo:lo + chunk]]), axis=1, count=n_bits).sum(axis=0, dtype=np.int64)
    return counts
