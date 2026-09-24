# Sub-project B (FPNet as a Channel 2 term) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train our own leak-free FPNet (spectrum -> 6,930-bit fingerprint logits), add it to Channel 2's score as `v · standardised(f · z)`, choose `v` and gate it with pre-registered rules, and ship it to Kaggle.

**Architecture:** Offline, three frozen artefacts are built once: evaluation cohorts + training keys (`data/processed/fpnet/cohorts.json`), a compact on-disk spectra store (`data/processed/fpnet/store/`), and the pool's selected-bit fingerprints (`data/processed/pool/fp_fpnet.npy`). A PyTorch FPNet (public architecture, own training) trains locally on the store. Channel 2's ranking and the fast tuning path gain one optional term; notebook 04 tunes `v` and runs the report gates; the submission loads weights from a private Kaggle dataset and fails hard if they are missing.

**Tech Stack:** Python 3.11, numpy, pandas 3.0.5, pyarrow, PyTorch 2.14 (CUDA, RTX 4060 8 GB), RDKit 2026.03.3 (offline only), pytest, Kaggle CLI.

**Spec:** `docs/superpowers/specs/2026-09-24-subproject-b-fpnet-design.md`

## Global Constraints

- Python: always `C:\Users\alher\anaconda3\envs\casmi2026\python.exe` (the PATH python is a broken base Anaconda). Never run conda operations.
- Never load the full `train.parquet` spectra in a smoke-test script; the machine pages past ~5.4 GB RSS. Scripts that scan train (`build_spectra_store.py`, `train_fpnet.py`) are **run by the user**, not by an agent.
- Notebooks are run by the user; Claude writes cells and fills findings in **Spanish, four-part format** (Qué analizamos / Qué hallazgo buscamos / Qué hallazgo hemos encontrado / Qué significa para el proyecto).
- `inchikey14` arrays are object dtype: membership checks use Python `set`s, never `np.isin` on object arrays.
- Exclusion from training is by exact `inchikey14` (spec Section 1); every cohort result is also reported by max-Tanimoto stratum (bins < 0.5, 0.5-0.7, 0.7-0.85, >= 0.85).
- Channel 2 parameters other than `v` stay at `channel2.SHIPPED_PARAMS` (200 Da, 100 analogs, p = 1, w = 16, tau = 0.80).
- Fingerprint = Morgan r2 4096 + Morgan r3 4096 + RDKit topological 2048 (maxPath 6) + MACCS 167 = 10,407 bits; selection fitted on `cohorts["train"]` only, target 6,930 bits.
- Kaggle: ask the user before every `kaggle ... push/version/create/submit`, and share the web URL.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Model checkpoints go under `models/fpnet/<run>/` (git-ignored).

## Review Focus

1. A spectrum with zero peaks after `prep_peaks` (all peaks above precursor + 1.5, or an empty list) -> that spectrum contributes no logits; a molecule with no usable spectrum gets `z = None` and its FPNet term is 0 (never NaN, never a crash). Pinned in Tasks 4 and 7.
2. Adduct / instrument strings not in the public lists (train has 121 adducts) and missing columns (`instrument_type`, `ionization_mode`, `collision_energy_ev` absent, as in the repo's test fixtures) -> `<unk>` / "other" / defaults, never `KeyError`. Pinned in Task 3.
3. `collision_energy_ev` None, empty, NaN or multi-valued -> 25.0 or the mean of the non-NaN values. Pinned in Task 3.
4. A candidate set of size 1, or all candidates with equal `f · z` -> standardised term all zeros, not NaN (NaN silently breaks `lexsort` ordering). Pinned in Task 7.
5. A noisy spectrum with thousands of peaks (real train has 3,670-peak spectra) -> `prep_peaks` stays linear; the public version rebuilds a set inside a list comprehension (quadratic). Pinned in Task 3 with a timing test.

Also: a checkpoint whose `nbits` does not match the pool fingerprint file -> `ValueError` at load (Task 4), and missing weights in the submission -> hard error (Task 9).

---

### Task 1: Frozen cohorts and the leak guard

**Files:**
- Create: `src/fpnet_data.py`
- Modify: `src/class2eval.py` (add `REPORT_B_LIBS`, `report_b_cohort`)
- Create: `scripts/define_fpnet_cohorts.py`
- Test: `tests/test_fpnet_data.py`, `tests/test_class2eval.py`

**Interfaces:**
- Produces: `fpnet_data.FPNET_DIR: Path`, `fpnet_data.COHORTS_JSON: Path`, `fpnet_data.training_keys(all_keys, cohorts: dict) -> set`, `fpnet_data.assert_no_leak(train_keys, cohorts: dict) -> None` (raises `AssertionError`), `fpnet_data.internal_split(keys, fraction=0.05, seed=42) -> tuple[list[str], list[str]]`, `fpnet_data.save_cohorts(path, cohorts: dict) -> None`, `fpnet_data.load_cohorts(path=COHORTS_JSON) -> dict[str, list[str]]` with keys `tuning, report_a, report_b, train, internal_val`; `class2eval.report_b_cohort(meta, pool, exclude, n=500, seed=42) -> list[str]`.

- [ ] **Step 1: Write the failing tests**

`tests/test_fpnet_data.py`:
```python
import pytest

from src import fpnet_data


def test_training_keys_removes_every_cohort():
    cohorts = {"tuning": ["A"], "report_a": ["B"], "report_b": ["C"]}
    assert fpnet_data.training_keys(["A", "B", "C", "D", "E"], cohorts) == {"D", "E"}


def test_assert_no_leak_fires_on_a_planted_key():
    fpnet_data.assert_no_leak({"D", "E"}, {"tuning": ["A"], "report_b": ["C"]})
    with pytest.raises(AssertionError, match="report_b"):
        fpnet_data.assert_no_leak({"D", "C"}, {"tuning": ["A"], "report_b": ["C"]})


def test_internal_split_is_disjoint_seeded_and_sized():
    keys = [f"K{i:03d}" for i in range(200)]
    train, val = fpnet_data.internal_split(keys, fraction=0.05, seed=1)
    assert len(val) == 10 and len(train) == 190
    assert not set(train) & set(val)
    assert fpnet_data.internal_split(keys, fraction=0.05, seed=1) == (train, val)


def test_cohorts_round_trip(tmp_path):
    cohorts = {"tuning": ["A"], "report_a": ["B"], "report_b": ["C"], "train": ["D"], "internal_val": ["E"]}
    fpnet_data.save_cohorts(tmp_path / "c.json", cohorts)
    assert fpnet_data.load_cohorts(tmp_path / "c.json") == cohorts
```

Append to `tests/test_class2eval.py`:
```python
def test_report_b_cohort_keeps_single_library_coconut_structures_only(tmp_path):
    meta = pd.DataFrame(
        {
            "inchikey14": ["S1", "S1", "S2", "S3", "S3", "S4", "S5", "S6"],
            "ingest_lib": ["riken", "riken", "gnps", "riken", "mona", "massbank", "msdial", "mona"],
        }
    )
    pool = _tiny_pool(tmp_path, ["S1", "S2", "S3", "S4", "S5", "S6"],
                      ["coconut", "coconut", "coconut", "train", "coconut", "coconut"],
                      [100.0, 101.0, 102.0, 103.0, 104.0, 105.0])
    # S2: gnps; S3: two libraries; S4: not in COCONUT; S5: excluded; S1 and S6 eligible
    assert class2eval.report_b_cohort(meta, pool, exclude={"S5"}, n=10) == ["S1", "S6"]
    one = class2eval.report_b_cohort(meta, pool, exclude={"S5"}, n=1, seed=3)
    assert len(one) == 1 and one[0] in {"S1", "S6"}
    assert class2eval.report_b_cohort(meta, pool, exclude={"S5"}, n=1, seed=3) == one
```
(`_tiny_pool` already exists in `tests/test_class2eval.py`; check its signature `(tmp_path, keys, sources, masses)` before relying on it.)

- [ ] **Step 2: Run tests to verify they fail**

Run: `C:\Users\alher\anaconda3\envs\casmi2026\python.exe -m pytest tests/test_fpnet_data.py tests/test_class2eval.py -q`
Expected: FAIL (`ModuleNotFoundError: src.fpnet_data`, `AttributeError: report_b_cohort`).

- [ ] **Step 3: Implement**

`src/fpnet_data.py`:
```python
"""Leak-free data definition for sub-project B (FPNet spec, Section 1): the
frozen evaluation cohorts, the structures FPNet may train on, and the check
that the two never meet. Membership uses Python sets (object-dtype keys; see
the np.isin incident in README)."""
import json
from pathlib import Path

import numpy as np

from src import config

FPNET_DIR = config.DATA_PROCESSED_DIR / "fpnet"
COHORTS_JSON = FPNET_DIR / "cohorts.json"
INTERNAL_VAL_FRACTION = 0.05
EVALUATION_COHORTS = ("tuning", "report_a", "report_b")


def training_keys(all_keys, cohorts: dict) -> set:
    held = set()
    for keys in cohorts.values():
        held |= set(keys)
    return set(all_keys) - held


def assert_no_leak(train_keys, cohorts: dict) -> None:
    train_keys = set(train_keys)
    leaks = {name: sorted(train_keys & set(keys))[:5] for name, keys in cohorts.items() if train_keys & set(keys)}
    if leaks:
        raise AssertionError(f"evaluation structures in FPNet training data: {leaks}")


def internal_split(keys, fraction: float = INTERNAL_VAL_FRACTION, seed: int = config.RANDOM_STATE):
    """(train, val) by structure; val is `fraction` of the keys, seeded. Val is
    used only for early stopping and training curves (spec Section 1)."""
    keys = sorted(set(keys))
    n_val = int(round(len(keys) * fraction))
    rng = np.random.default_rng(seed)
    val = set(rng.choice(np.array(keys, dtype=object), size=n_val, replace=False).tolist()) if n_val else set()
    return [k for k in keys if k not in val], sorted(val)


def save_cohorts(path: Path, cohorts: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({name: sorted(keys) for name, keys in cohorts.items()}, indent=0))


def load_cohorts(path: Path = COHORTS_JSON) -> dict:
    return json.loads(Path(path).read_text())
```

Add to `src/class2eval.py` (after `tuning_cohort`):
```python
REPORT_B_LIBS = ("riken", "massbank", "msdial", "mona")


def report_b_cohort(meta: pd.DataFrame, pool, exclude, n: int = 500, seed: int = config.RANDOM_STATE) -> list[str]:
    """FPNet spec Section 1, "Report B": rarely studied structures -- measured
    by exactly one library across all of train, that library one of
    REPORT_B_LIBS (gnps excluded for its labels), present in the pool as
    COCONUT (so the truth is a legitimate candidate), not in `exclude`
    (tuning and report-A keys). `n` drawn once, seeded; sorted."""
    per_key = meta.groupby("inchikey14", sort=True)["ingest_lib"].agg(["nunique", "first"])
    single = per_key.index[(per_key["nunique"] == 1) & per_key["first"].isin(REPORT_B_LIBS)]
    exclude = set(exclude)
    eligible = []
    for key in single:
        row = pool.row_of.get(key)
        if key not in exclude and row is not None and pool.source[row] == "coconut":
            eligible.append(key)
    if len(eligible) <= n:
        return sorted(eligible)
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(np.array(eligible, dtype=object), size=n, replace=False).tolist())
```

`scripts/define_fpnet_cohorts.py`:
```python
"""Freeze sub-project B's cohorts and FPNet training keys (run once, by the user).

Usage (repo root): C:\\Users\\alher\\anaconda3\\envs\\casmi2026\\python.exe scripts/define_fpnet_cohorts.py
Reads train metadata (2 columns) and the pool; writes data/processed/fpnet/cohorts.json.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import class2eval, config, data, fpnet_data  # noqa: E402
from src import pool as pool_mod  # noqa: E402


def main() -> None:
    meta = data.load_metadata(config.TRAIN_PARQUET, columns=["inchikey14", "ingest_lib"])
    pool = pool_mod.load_pool()
    tuning = class2eval.tuning_cohort(meta)
    report_a = class2eval.report_cohort(meta)
    report_b = class2eval.report_b_cohort(meta, pool, exclude=set(tuning) | set(report_a))
    evaluation = {"tuning": tuning, "report_a": report_a, "report_b": report_b}
    train, val = fpnet_data.internal_split(fpnet_data.training_keys(meta["inchikey14"].dropna().unique(), evaluation))
    fpnet_data.assert_no_leak(set(train) | set(val), evaluation)
    fpnet_data.save_cohorts(fpnet_data.COHORTS_JSON, {**evaluation, "train": train, "internal_val": val})
    for name, keys in {**evaluation, "train": train, "internal_val": val}.items():
        print(f"{name}: {len(keys):,}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `C:\Users\alher\anaconda3\envs\casmi2026\python.exe -m pytest tests/ -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/fpnet_data.py src/class2eval.py scripts/define_fpnet_cohorts.py tests/test_fpnet_data.py tests/test_class2eval.py
git commit -m "Freeze sub-project B cohorts and guard FPNet training keys against leaks"
```

- [ ] **Step 6 (user runs):** `C:\Users\alher\anaconda3\envs\casmi2026\python.exe scripts/define_fpnet_cohorts.py`. Expected: tuning 1,500; report_a 250; report_b 500 (spec estimates ~1,855 eligible); train + internal_val ≈ 275,810 − 2,250. Record the printed sizes in the README Progress log.

---

### Task 2: Target fingerprints and bit selection

**Files:**
- Create: `src/fingerprints.py`
- Modify: `src/pool.py` (add `FPNET_FP_FILE`, `fp_dot`, `load_fpnet_fingerprints`)
- Create: `scripts/build_fpnet_fingerprints.py`
- Test: `tests/test_fingerprints.py`, `tests/test_pool.py`

**Interfaces:**
- Consumes: `fpnet_data.load_cohorts()["train"]`, `pool.load_pool()`.
- Produces: `fingerprints.N_FULL = 10407`, `fingerprints.TARGET_BITS = 6930`, `fingerprints.full_fingerprint(smiles: str) -> np.ndarray | None` (uint8 0/1, length 10,407), `fingerprints.select_bits(counts, n_structures, target=6930) -> np.ndarray` (sorted int64 indices); `pool.fp_dot(packed: np.ndarray, z: np.ndarray) -> np.ndarray` (float32, one value per row), `pool.FPNET_FP_FILE = "fp_fpnet.npy"`, `pool.load_fpnet_fingerprints(directory=POOL_DIR, name=FPNET_FP_FILE) -> np.ndarray` (packed uint8, memory-mapped, aligned with pool rows). Files: `data/processed/pool/fp_fpnet.npy`, `data/processed/fpnet/bits.npy`.

- [ ] **Step 1: Write the failing tests**

`tests/test_fingerprints.py`:
```python
import numpy as np

from src import fingerprints


def test_full_fingerprint_length_determinism_and_bad_input():
    a = fingerprints.full_fingerprint("CCO")
    assert a.dtype == np.uint8 and a.shape == (fingerprints.N_FULL,) and fingerprints.N_FULL == 10407
    assert 0 < a.sum() < fingerprints.N_FULL
    assert np.array_equal(a, fingerprints.full_fingerprint("CCO"))
    assert not np.array_equal(a, fingerprints.full_fingerprint("CCCCO"))
    assert fingerprints.full_fingerprint("not a smiles") is None
    assert fingerprints.full_fingerprint("") is None


def test_select_bits_drops_constant_bits_and_meets_the_target():
    counts = np.array([0, 5, 10, 3, 10])  # bit 0 never set, bits 2 and 4 set in every structure
    assert fingerprints.select_bits(counts, n_structures=10, target=2).tolist() == [1, 3]
    counts = np.array([9, 8, 7, 6])
    assert fingerprints.select_bits(counts, n_structures=10, target=2).tolist() == [0, 1]
    assert len(fingerprints.select_bits(np.array([8, 8, 8]), n_structures=10, target=2)) <= 2
```

Append to `tests/test_pool.py`:
```python
def test_fp_dot_matches_dense_product():
    rng = np.random.default_rng(0)
    dense = rng.integers(0, 2, size=(4, 13)).astype(np.uint8)
    z = rng.normal(size=13).astype(np.float32)
    packed = np.packbits(dense, axis=1)
    assert np.allclose(pool_mod.fp_dot(packed, z), dense.astype(np.float32) @ z, atol=1e-5)
    assert pool_mod.fp_dot(packed[:0], z).shape == (0,)
```
(check the import alias used in `tests/test_pool.py` and match it.)

- [ ] **Step 2: Run tests to verify they fail**

Run: `C:\Users\alher\anaconda3\envs\casmi2026\python.exe -m pytest tests/test_fingerprints.py tests/test_pool.py -q`
Expected: FAIL (module / attribute missing).

- [ ] **Step 3: Implement**

`src/fingerprints.py`:
```python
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
```

Add to `src/pool.py`:
```python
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
```

`scripts/build_fpnet_fingerprints.py`:
```python
"""Pool fingerprints for FPNet (run once, by the user; ~10-20 min on all cores).

Usage (repo root):
  C:\\Users\\alher\\anaconda3\\envs\\casmi2026\\python.exe scripts/build_fpnet_fingerprints.py
  ... --bits PATH --out-name fp_public.npy   # apply an external selection (the public fp_bits.npy)

Writes data/processed/fpnet/pool_fp_full.npy (10,407 bits packed, reused if present),
data/processed/fpnet/bits.npy (selection fitted on cohorts["train"]; not written with --bits)
and data/processed/pool/<out-name> (selected bits packed, aligned with pool rows).
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src import fingerprints, fpnet_data  # noqa: E402
from src import pool as pool_mod  # noqa: E402

FULL_BYTES = (fingerprints.N_FULL + 7) // 8
CHUNK = 20_000


def packed_full(smiles: str) -> np.ndarray:
    dense = fingerprints.full_fingerprint(smiles)
    return np.packbits(dense) if dense is not None else np.zeros(FULL_BYTES, dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bits", type=Path, default=None)
    parser.add_argument("--out-name", default=pool_mod.FPNET_FP_FILE)
    args = parser.parse_args()
    start = time.time()
    pool = pool_mod.load_pool()
    n = len(pool.inchikey14)
    full_path = fpnet_data.FPNET_DIR / "pool_fp_full.npy"
    fpnet_data.FPNET_DIR.mkdir(parents=True, exist_ok=True)
    if not full_path.exists():
        full = np.lib.format.open_memmap(full_path, mode="w+", dtype=np.uint8, shape=(n, FULL_BYTES))
        with Pool(max(1, (os.cpu_count() or 2) - 1)) as workers:
            for lo in range(0, n, CHUNK):
                full[lo:lo + CHUNK] = np.stack(workers.map(packed_full, pool.smiles[lo:lo + CHUNK].tolist(), chunksize=200))
                print(f"[{time.time() - start:6.0f}s] {min(lo + CHUNK, n):,}/{n:,}", flush=True)
        full.flush()
        del full
    full = np.load(full_path, mmap_mode="r")

    if args.bits is None:
        train_rows = np.sort([pool.row_of[k] for k in fpnet_data.load_cohorts()["train"] if k in pool.row_of])
        counts = np.zeros(fingerprints.N_FULL, dtype=np.int64)
        for lo in range(0, len(train_rows), CHUNK):
            counts += np.unpackbits(full[train_rows[lo:lo + CHUNK]], axis=1, count=fingerprints.N_FULL).sum(axis=0)
        bits = fingerprints.select_bits(counts, len(train_rows))
        np.save(fpnet_data.FPNET_DIR / "bits.npy", bits)
    else:
        bits = np.load(args.bits).astype(np.int64)

    out = np.lib.format.open_memmap(pool_mod.POOL_DIR / args.out_name, mode="w+", dtype=np.uint8,
                                    shape=(n, (len(bits) + 7) // 8))
    for lo in range(0, n, CHUNK):
        dense = np.unpackbits(full[lo:lo + CHUNK], axis=1, count=fingerprints.N_FULL)[:, bits]
        out[lo:lo + CHUNK] = np.packbits(dense, axis=1)
    out.flush()
    empty = sum(int((~full[lo:lo + CHUNK].any(axis=1)).sum()) for lo in range(0, n, CHUNK))
    print(json.dumps({"structures": n, "bits": int(len(bits)), "unparsable_or_empty": empty,
                      "seconds": round(time.time() - start)}, indent=2))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `C:\Users\alher\anaconda3\envs\casmi2026\python.exe -m pytest tests/ -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/fingerprints.py src/pool.py scripts/build_fpnet_fingerprints.py tests/test_fingerprints.py tests/test_pool.py
git commit -m "Add FPNet target fingerprints, train-only bit selection and fp_dot"
```

- [ ] **Step 6 (user runs, after Task 1 Step 6):** `C:\Users\alher\anaconda3\envs\casmi2026\python.exe scripts/build_fpnet_fingerprints.py`. Expected: `bits` close to 6,930 (≤ 6,930), a small `unparsable_or_empty`. Record in the README Progress log.

---

### Task 3: Compact spectra store

**Files:**
- Create: `src/spectra_store.py`
- Create: `scripts/build_spectra_store.py`
- Test: `tests/test_spectra_store.py`

**Interfaces:**
- Produces: `spectra_store.MAX_PEAKS = 128`, `ADDUCT_LIST`, `ADDUCT_IX`, `INSTR_LIST`, `instr_family(s) -> int`, `prep_peaks(mz, intensity, precursor_mz) -> tuple[np.ndarray, np.ndarray]`, `collision_energy(value) -> float`, `polarity(mode, adduct) -> float`, dataclass `EncodedSpectra(mz, intensity, n_peaks, precursor_mz, adduct, instrument, collision_energy, polarity)` with `__len__`, `encode_rows(df: pd.DataFrame) -> EncodedSpectra`, `STORE_DIR = FPNET_DIR / "store"`, `build_store(train_path, out_dir, log=print) -> int`, `open_store(directory=STORE_DIR) -> tuple[EncodedSpectra, pd.DataFrame]` (rows frame: `inchikey14`, `ingest_lib`, one row per train row in file order).

- [ ] **Step 1: Write the failing tests**

`tests/test_spectra_store.py`:
```python
import time

import numpy as np
import pandas as pd

from src import spectra_store as ss


def test_prep_peaks_cuts_above_precursor_floors_and_caps():
    mz = np.array([50.0, 60.0, 99.0, 102.0, 300.0])
    it = np.array([1.0, 0.0001, 0.5, 0.2, 0.9])
    out_mz, out_it = ss.prep_peaks(mz, it, 100.0)
    assert out_mz.tolist() == [50.0, 99.0]  # 60 below the 1e-3 floor; 102 and 300 above precursor + 1.5
    assert np.allclose(out_it, np.sqrt([1.0, 0.5]))
    many = np.linspace(10, 900, 3000)
    out_mz, _ = ss.prep_peaks(many, np.linspace(1.0, 0.01, 3000), 1000.0)
    assert len(out_mz) == ss.MAX_PEAKS and np.all(np.diff(out_mz) > 0)
    assert ss.prep_peaks(np.array([200.0]), np.array([1.0]), 100.0)[0].size == 0
    assert ss.prep_peaks(np.array([]), np.array([]), 100.0)[0].size == 0


def test_prep_peaks_stays_fast_on_noisy_spectra():
    rng = np.random.default_rng(0)
    mz, it = np.sort(rng.uniform(50, 1000, 5000)), rng.uniform(0.01, 1, 5000)
    start = time.time()
    for _ in range(20):
        ss.prep_peaks(mz, it, 1000.0)
    assert time.time() - start < 1.0


def test_defaults_for_unknown_or_missing_fields():
    assert ss.ADDUCT_LIST[ss.ADDUCT_IX.get("[M+Weird]+", ss.ADDUCT_IX["<unk>"])] == "<unk>"
    assert ss.instr_family(None) == 4 and ss.instr_family("timsTOF Pro") == 0
    assert ss.collision_energy(None) == 25.0
    assert ss.collision_energy(np.array([])) == 25.0
    assert ss.collision_energy(np.array([np.nan, 20.0, 40.0])) == 30.0
    assert ss.collision_energy([np.nan]) == 25.0
    assert ss.polarity("negative", "[M+H]+") == -1.0
    assert ss.polarity(None, "[M-H]-") == -1.0 and ss.polarity(None, "[M+H]+") == 1.0


def test_encode_rows_without_optional_columns():
    df = pd.DataFrame(
        {
            "precursor_mz": [101.0, 201.0],
            "adduct": ["[M+H]+", "[M+Weird]+"],
            "ms2_mzs": [[50.0, 60.0], [300.0]],  # second: only peak above precursor
            "ms2_normalized_intensities": [[1.0, 0.5], [1.0]],
        }
    )
    enc = ss.encode_rows(df)
    assert len(enc) == 2 and enc.n_peaks.tolist() == [2, 0]
    assert enc.mz.shape == (2, ss.MAX_PEAKS) and enc.mz[0, :2].tolist() == [50.0, 60.0]
    assert enc.adduct[1] == ss.ADDUCT_IX["<unk>"] and enc.collision_energy.tolist() == [25.0, 25.0]
    assert enc.polarity.tolist() == [1.0, 1.0] and enc.instrument.tolist() == [4, 4]


def test_build_and_open_store_round_trip(tmp_path):
    df = pd.DataFrame(
        {
            "inchikey14": ["A", "B", "C"],
            "ingest_lib": ["riken", "gnps", "mona"],
            "precursor_mz": [101.0, 201.0, 151.0],
            "adduct": ["[M+H]+"] * 3,
            "instrument_type": ["timsTOF", "Orbitrap", None],
            "ionization_mode": ["positive", "positive", "negative"],
            "collision_energy_ev": [[20.0], None, [10.0, 30.0]],
            "ms2_mzs": [[50.0], [60.0, 70.0], [80.0]],
            "ms2_normalized_intensities": [[1.0], [1.0, 0.25], [1.0]],
        }
    )
    df.to_parquet(tmp_path / "train.parquet", row_group_size=2)
    assert ss.build_store(tmp_path / "train.parquet", tmp_path / "store", log=lambda _m: None) == 3
    enc, rows = ss.open_store(tmp_path / "store")
    assert rows["inchikey14"].tolist() == ["A", "B", "C"] and rows["ingest_lib"].tolist() == ["riken", "gnps", "mona"]
    assert enc.n_peaks.tolist() == [1, 2, 1] and enc.instrument.tolist() == [0, 1, 4]
    assert enc.collision_energy.tolist() == [20.0, 25.0, 20.0] and enc.polarity.tolist() == [1.0, 1.0, -1.0]
    assert np.allclose(enc.intensity[1, :2].astype(np.float32), [1.0, 0.5])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `C:\Users\alher\anaconda3\envs\casmi2026\python.exe -m pytest tests/test_spectra_store.py -q`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement**

`src/spectra_store.py`:
```python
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
    pd.DataFrame({"inchikey14": np.concatenate(keys), "ingest_lib": np.concatenate(libs)}).to_parquet(out_dir / "rows.parquet")
    return n


def open_store(directory: Path = STORE_DIR) -> tuple[EncodedSpectra, pd.DataFrame]:
    directory = Path(directory)
    encoded = EncodedSpectra(**{f.name: np.load(directory / f"{f.name}.npy", mmap_mode="r") for f in fields(EncodedSpectra)})
    return encoded, pd.read_parquet(directory / "rows.parquet")
```

`scripts/build_spectra_store.py`:
```python
"""Build the FPNet spectra store from train.parquet (run once, by the user; reads one
row group at a time, peak RSS ~1 GB).

Usage (repo root): C:\\Users\\alher\\anaconda3\\envs\\casmi2026\\python.exe scripts/build_spectra_store.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, spectra_store  # noqa: E402

if __name__ == "__main__":
    start = time.time()
    n = spectra_store.build_store(config.TRAIN_PARQUET, spectra_store.STORE_DIR,
                                  log=lambda m: print(f"[{time.time() - start:6.0f}s] {m}", flush=True))
    print(f"done: {n:,} rows in {time.time() - start:.0f}s -> {spectra_store.STORE_DIR}")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `C:\Users\alher\anaconda3\envs\casmi2026\python.exe -m pytest tests/ -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/spectra_store.py scripts/build_spectra_store.py tests/test_spectra_store.py
git commit -m "Add FPNet input encoding and the on-disk spectra store"
```

- [ ] **Step 6 (user runs):** `C:\Users\alher\anaconda3\envs\casmi2026\python.exe scripts/build_spectra_store.py`. Expected: 2,539,608 rows, 20 row groups logged. Record the time and the share of rows with `n_peaks == 0` in the README Progress log.

---

### Task 4: FPNet model, inference and checkpoints

**Files:**
- Create: `src/fpnet.py`
- Test: `tests/test_fpnet.py`

**Interfaces:**
- Consumes: `spectra_store.EncodedSpectra`, `spectra_store.ADDUCT_LIST`, `spectra_store.INSTR_LIST`.
- Produces: `fpnet.FPNet(nbits, d=512, layers=6, heads=8, drop=0.1)` (attribute `nbits`; parameter names identical to the public notebook's), `fpnet.batch_inputs(enc, rows, device) -> tuple[Tensor, ...]`, `fpnet.predict_logits(model, enc, rows=None, batch_size=512) -> np.ndarray` (float32 `(len(rows), nbits)`, NaN rows for spectra with no peaks), `fpnet.average_by_molecule(z, molecule_ids) -> dict[str, np.ndarray | None]`, `fpnet.save_checkpoint(path, model, bits, extra=None)`, `fpnet.load_checkpoint(path, device="cpu") -> tuple[FPNet, np.ndarray | None]`, `fpnet.check_compatible(model, fp_packed) -> None` (raises `ValueError`).

- [ ] **Step 1: Write the failing tests**

`tests/test_fpnet.py`:
```python
import numpy as np
import pandas as pd
import pytest
import torch

from src import fpnet
from src import spectra_store as ss


def _encoded():
    df = pd.DataFrame(
        {
            "precursor_mz": [101.0, 201.0, 151.0],
            "adduct": ["[M+H]+"] * 3,
            "ms2_mzs": [[50.0, 60.0], [300.0], [80.0]],  # row 1 has no usable peak
            "ms2_normalized_intensities": [[1.0, 0.5], [1.0], [1.0]],
        }
    )
    return ss.encode_rows(df)


def _small_model(nbits=20):
    torch.manual_seed(0)
    return fpnet.FPNet(nbits, d=32, layers=2, heads=4)


def test_forward_shapes_and_public_parameter_names():
    model = _small_model()
    out = model(*fpnet.batch_inputs(_encoded(), np.array([0, 2]), torch.device("cpu")))
    assert out.shape == (2, 20)
    names = set(model.state_dict())
    for name in ["mz_emb.inv", "nl_emb.inv", "pk.weight", "prec_emb.inv", "ad.weight", "ins.weight",
                 "gl.weight", "blocks.1.qkv.weight", "blocks.1.ff.3.weight", "norm.weight", "head.3.weight"]:
        assert name in names, name


def test_predict_logits_leaves_empty_spectra_nan_and_average_skips_them():
    model = _small_model()
    z = fpnet.predict_logits(model, _encoded(), batch_size=2)
    assert z.shape == (3, 20) and np.isnan(z[1]).all() and not np.isnan(z[[0, 2]]).any()
    by_mol = fpnet.average_by_molecule(z, np.array(["m1", "m2", "m1"], dtype=object))
    assert np.allclose(by_mol["m1"], z[[0, 2]].mean(axis=0)) and by_mol["m2"] is None


def test_checkpoint_round_trip_and_compatibility(tmp_path):
    model = _small_model()
    fpnet.save_checkpoint(tmp_path / "m.pt", model, np.arange(20))
    loaded, bits = fpnet.load_checkpoint(tmp_path / "m.pt")
    enc = _encoded()
    assert np.allclose(fpnet.predict_logits(model, enc), fpnet.predict_logits(loaded, enc), equal_nan=True)
    assert bits.tolist() == list(range(20))
    fpnet.check_compatible(loaded, np.zeros((5, 3), np.uint8))  # 20 bits -> 3 bytes
    with pytest.raises(ValueError):
        fpnet.check_compatible(loaded, np.zeros((5, 4), np.uint8))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `C:\Users\alher\anaconda3\envs\casmi2026\python.exe -m pytest tests/test_fpnet.py -q`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement**

`src/fpnet.py`:
```python
"""FPNet: spectrum -> fingerprint-bit logits (FPNet spec, Section 2). The
architecture and parameter names are the public 0.339 notebook's, so its
checkpoints load here for the LB reference submission; the training is ours
(src/fpnet_train.py). Ranking a candidate by `f · z` is the Bernoulli
log-likelihood up to a per-query constant."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.spectra_store import ADDUCT_LIST, INSTR_LIST, EncodedSpectra


class SinEmb(nn.Module):
    def __init__(self, dim, lo=-2.0, hi=3.2, power=1.0):
        super().__init__()
        n = dim // 2
        wav = torch.pow(10.0, (hi - lo) * torch.pow(torch.linspace(0, 1, n), power) + lo)
        self.register_buffer("inv", (2 * math.pi) / wav)

    def forward(self, x):
        a = x.unsqueeze(-1) * self.inv
        return torch.cat([torch.sin(a), torch.cos(a)], -1)


class Block(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.h = h
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, pad):
        B, N, D = x.shape
        y = self.n1(x)
        q, k, v = self.qkv(y).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=(~pad)[:, None, None, :])
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, N, D)))
        return x + self.drop(self.ff(self.n2(x)))


class FPNet(nn.Module):
    def __init__(self, nbits, d=512, layers=6, heads=8, drop=0.1):
        super().__init__()
        self.nbits, self.d = nbits, d
        self.mz_emb = SinEmb(d)
        self.nl_emb = SinEmb(d)
        self.pk = nn.Linear(2 * d + 1, d)
        self.prec_emb = SinEmb(d)
        self.ad = nn.Embedding(len(ADDUCT_LIST), d)
        self.ins = nn.Embedding(len(INSTR_LIST), d)
        self.gl = nn.Linear(d + 3, d)
        self.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, 2048), nn.GELU(), nn.Dropout(drop), nn.Linear(2048, nbits))

    def forward(self, mz, it, pad, prec, ad, ins, ce, mode):
        B, N = mz.shape
        nl = (prec[:, None] - mz).clamp(min=0)
        p = self.pk(torch.cat([self.mz_emb(mz), self.nl_emb(nl), it.unsqueeze(-1)], -1))
        g = self.gl(torch.cat([self.prec_emb(prec), (ce / 100.0).unsqueeze(-1), mode.unsqueeze(-1),
                               torch.log1p(prec).unsqueeze(-1) / 10.0], -1)) + self.ad(ad) + self.ins(ins)
        x = torch.cat([g.unsqueeze(1), p], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], 1)
        for block in self.blocks:
            x = block(x, pad)
        x = self.norm(x)
        mask = (~pad[:, 1:]).float().unsqueeze(-1)
        mean = (x[:, 1:] * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.head(torch.cat([x[:, 0], mean], -1))


def batch_inputs(enc: EncodedSpectra, rows, device):
    rows = np.asarray(rows, dtype=np.int64)
    n = enc.n_peaks[rows].astype(np.int64)
    width = max(int(n.max()) if len(n) else 1, 1)
    as_t = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=device)  # noqa: E731
    return (
        as_t(enc.mz[rows, :width].astype(np.float32)),
        as_t(enc.intensity[rows, :width].astype(np.float32)),
        as_t(np.arange(width)[None, :] >= n[:, None]),
        as_t(enc.precursor_mz[rows].astype(np.float32)),
        as_t(enc.adduct[rows].astype(np.int64)),
        as_t(enc.instrument[rows].astype(np.int64)),
        as_t(enc.collision_energy[rows].astype(np.float32)),
        as_t(enc.polarity[rows].astype(np.float32)),
    )


@torch.no_grad()
def predict_logits(model: FPNet, enc: EncodedSpectra, rows=None, batch_size: int = 512) -> np.ndarray:
    device = next(model.parameters()).device
    rows = np.arange(len(enc)) if rows is None else np.asarray(rows, dtype=np.int64)
    out = np.full((len(rows), model.nbits), np.nan, dtype=np.float32)
    usable = np.flatnonzero(enc.n_peaks[rows] > 0)
    model.eval()
    for lo in range(0, len(usable), batch_size):
        part = usable[lo:lo + batch_size]
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            z = model(*batch_inputs(enc, rows[part], device))
        out[part] = z.float().cpu().numpy()
    return out


def average_by_molecule(z: np.ndarray, molecule_ids) -> dict:
    """Mean logits over each molecule's spectra with usable peaks; None when
    none has any (its FPNet term is then 0)."""
    result = {}
    groups = pd.Series(np.arange(len(z))).groupby(np.asarray(molecule_ids, dtype=object), sort=False).groups
    for molecule_id, idx in groups.items():
        block = z[np.asarray(idx)]
        ok = ~np.isnan(block[:, 0])
        result[molecule_id] = block[ok].mean(axis=0) if ok.any() else None
    return result


def save_checkpoint(path: Path, model: FPNet, bits, extra: dict | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "nbits": model.nbits, "d": model.d, "layers": len(model.blocks),
                "bits": np.asarray(bits, dtype=np.int64), "extra": extra or {}}, path)


def load_checkpoint(path: Path, device="cpu"):
    """Our checkpoints and the public notebook's (`model`, `nbits`, `d`,
    `layers`; no `bits`) both load."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = FPNet(ck["nbits"], d=ck["d"], layers=ck["layers"])
    model.load_state_dict(ck["model"])
    bits = ck.get("bits")
    return model.to(device).eval(), (None if bits is None else np.asarray(bits, dtype=np.int64))


def check_compatible(model: FPNet, fp_packed: np.ndarray) -> None:
    if fp_packed.shape[1] != (model.nbits + 7) // 8:
        raise ValueError(f"model predicts {model.nbits} bits but the pool fingerprints have {fp_packed.shape[1]} bytes")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `C:\Users\alher\anaconda3\envs\casmi2026\python.exe -m pytest tests/ -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/fpnet.py tests/test_fpnet.py
git commit -m "Add the FPNet model, batched inference and checkpoints"
```

---

### Task 5: Training loop, internal validation and the training script

**Files:**
- Create: `src/fpnet_train.py`
- Create: `scripts/train_fpnet.py`
- Test: `tests/test_fpnet_train.py`

**Interfaces:**
- Consumes: `fpnet.*` (Task 4), `spectra_store.open_store`, `pool.load_pool`, `pool.load_fpnet_fingerprints`, `pool.window`, `pool.fp_dot`, `fpnet_data.load_cohorts`, `fpnet_data.assert_no_leak`.
- Produces: `fpnet_train.TrainConfig` (dataclass: `epochs=8, batch_size=256, lr=3e-4, weight_decay=0.01, warmup_steps=2000, max_steps=None, d=512, layers=6, seed=42, log_every=500`), `fpnet_train.training_rows(rows_frame, n_peaks, keys: set, pool_row_of: dict, exclude_libs=()) -> tuple[np.ndarray, np.ndarray]` (store rows, target pool rows), `fpnet_train.validation_rows(rows_frame, n_peaks, keys: set, max_molecules=2000, per_molecule=3, seed=42) -> tuple[np.ndarray, np.ndarray]` (store rows, molecule ids), `fpnet_train.learning_rate(step, total, warmup, base) -> float`, `fpnet_train.window_mrr(molecule_z: dict, pool, fp_packed, ppm=8.5) -> dict` (`window_mrr`, `random_mrr`, `n`), `fpnet_train.make_validator(enc, rows, molecule_ids, pool, fp_packed) -> Callable[[FPNet], dict]`, `fpnet_train.train(model, enc, rows, target_rows, fp_packed, cfg, validate=None, on_epoch_end=None, log=print) -> list[dict]`.

- [ ] **Step 1: Write the failing tests**

`tests/test_fpnet_train.py`:
```python
import numpy as np
import pandas as pd
import torch

from src import fpnet, fpnet_train
from src import pool as pool_mod
from src import spectra_store as ss


def _toy(tmp_path):
    """Three structures, each with its own peak pattern, 30 spectra each."""
    rng = np.random.default_rng(0)
    patterns = {"A": [50.0, 70.0], "B": [60.0, 90.0], "C": [55.0, 95.0]}
    rows = []
    for key, peaks in patterns.items():
        for _ in range(30):
            rows.append({"inchikey14": key, "ingest_lib": "riken", "precursor_mz": 101.0, "adduct": "[M+H]+",
                         "ms2_mzs": list(np.array(peaks) + rng.normal(0, 0.001, 2)), "ms2_normalized_intensities": [1.0, 0.5]})
    frame = pd.DataFrame(rows)
    enc = ss.encode_rows(frame)
    dense = np.zeros((3, 16), np.uint8)
    dense[0, [0, 1, 2]] = 1
    dense[1, [5, 6, 7]] = 1
    dense[2, [10, 11, 12]] = 1
    pool_frame = pd.DataFrame({"inchikey14": ["A", "B", "C"], "smiles": ["a", "b", "c"],
                               "neutral_mass": [100.0, 100.0002, 100.0004], "source": ["train"] * 3})
    pool_mod.save_pool(pool_frame, np.zeros((3, 256), np.uint8), tmp_path)
    pool = pool_mod.load_pool(tmp_path)
    assert [pool.row_of[k] for k in ["A", "B", "C"]] == [0, 1, 2]  # saved sorted by mass
    fp_packed = np.packbits(dense, axis=1)
    return frame[["inchikey14", "ingest_lib"]], enc, pool, fp_packed


def test_training_rows_filters_keys_libraries_and_empty_spectra():
    rows_frame = pd.DataFrame({"inchikey14": ["A", "B", "C", "A"], "ingest_lib": ["riken", "enveda-180", "riken", "riken"]})
    n_peaks = np.array([3, 3, 3, 0])
    rows, targets = fpnet_train.training_rows(rows_frame, n_peaks, {"A", "B"}, {"A": 7, "B": 8}, exclude_libs=("enveda-180",))
    assert rows.tolist() == [0] and targets.tolist() == [7]


def test_validation_rows_caps_molecules_and_spectra():
    rows_frame = pd.DataFrame({"inchikey14": ["A"] * 5 + ["B"] * 2 + ["C"], "ingest_lib": ["x"] * 8})
    rows, ids = fpnet_train.validation_rows(rows_frame, np.ones(8, np.uint8), {"A", "B"}, max_molecules=10, per_molecule=3)
    assert sorted(set(ids)) == ["A", "B"] and (ids == "A").sum() == 3 and (ids == "B").sum() == 2


def test_learning_rate_warms_up_then_decays():
    assert fpnet_train.learning_rate(0, 100, 10, 1.0) == 0.1
    assert fpnet_train.learning_rate(9, 100, 10, 1.0) == 1.0
    assert fpnet_train.learning_rate(99, 100, 10, 1.0) < 0.01


def test_window_mrr_perfect_logits_score_one(tmp_path):
    _frame, _enc, pool, fp_packed = _toy(tmp_path)
    z = {k: np.where(np.unpackbits(fp_packed[pool.row_of[k]], count=16) > 0, 5.0, -5.0) for k in ["A", "B", "C"]}
    result = fpnet_train.window_mrr(z, pool, fp_packed)
    assert result["window_mrr"] == 1.0 and result["n"] == 3 and 0 < result["random_mrr"] < 1
    assert fpnet_train.window_mrr({"A": None}, pool, fp_packed)["window_mrr"] == 0.0


def test_training_learns_the_toy_problem(tmp_path):
    rows_frame, enc, pool, fp_packed = _toy(tmp_path)
    rows, targets = fpnet_train.training_rows(rows_frame, enc.n_peaks, {"A", "B", "C"}, pool.row_of)
    torch.manual_seed(0)
    model = fpnet.FPNet(16, d=32, layers=2, heads=4)
    cfg = fpnet_train.TrainConfig(epochs=15, batch_size=16, lr=1e-3, warmup_steps=5, log_every=10_000)
    val_rows, val_ids = fpnet_train.validation_rows(rows_frame, enc.n_peaks, {"A", "B", "C"})
    history = fpnet_train.train(model, enc, rows, targets, fp_packed, cfg,
                                validate=fpnet_train.make_validator(enc, val_rows, val_ids, pool, fp_packed),
                                log=lambda _m: None)
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert history[-1]["window_mrr"] == 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `C:\Users\alher\anaconda3\envs\casmi2026\python.exe -m pytest tests/test_fpnet_train.py -q`
Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement**

`src/fpnet_train.py`:
```python
"""FPNet training (FPNet spec, Section 2): binary cross-entropy over the
selected bits, AdamW, warm-up + cosine decay, mixed precision on CUDA. Internal
validation reports BCE and the MRR@25 of the truth among its pool candidates
within ±8.5 ppm ranked by `f · z` alone (plus the random-order MRR of the same
windows as a floor)."""
import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from src import config, fpnet
from src import pool as pool_mod


@dataclass
class TrainConfig:
    epochs: int = 8
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 2000
    max_steps: int | None = None
    d: int = 512
    layers: int = 6
    seed: int = config.RANDOM_STATE
    log_every: int = 500


def training_rows(rows_frame, n_peaks, keys: set, pool_row_of: dict, exclude_libs=()):
    exclude = set(exclude_libs)
    rows, targets = [], []
    for i, (key, lib) in enumerate(zip(rows_frame["inchikey14"].to_numpy(dtype=object), rows_frame["ingest_lib"].to_numpy(dtype=object))):
        if key in keys and lib not in exclude and n_peaks[i] > 0:
            target = pool_row_of.get(key)
            if target is not None:
                rows.append(i)
                targets.append(target)
    return np.asarray(rows, dtype=np.int64), np.asarray(targets, dtype=np.int64)


def validation_rows(rows_frame, n_peaks, keys: set, max_molecules: int = 2000, per_molecule: int = 3, seed: int = config.RANDOM_STATE):
    rng = np.random.default_rng(seed)
    by_key = {}
    for i, key in enumerate(rows_frame["inchikey14"].to_numpy(dtype=object)):
        if key in keys and n_peaks[i] > 0:
            by_key.setdefault(key, []).append(i)
    chosen = sorted(by_key)
    if len(chosen) > max_molecules:
        chosen = sorted(rng.choice(np.array(chosen, dtype=object), size=max_molecules, replace=False).tolist())
    rows, ids = [], []
    for key in chosen:
        picked = rng.choice(by_key[key], size=min(per_molecule, len(by_key[key])), replace=False)
        rows.extend(sorted(picked))
        ids.extend([key] * len(picked))
    return np.asarray(rows, dtype=np.int64), np.asarray(ids, dtype=object)


def learning_rate(step: int, total: int, warmup: int, base: float) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * 0.5 * (1 + math.cos(math.pi * progress))


def window_mrr(molecule_z: dict, pool, fp_packed, ppm: float = 8.5) -> dict:
    """Ties count in the truth's favour (strict `>`), so this is an upper
    bound under ties; `random_mrr` is the expected MRR of a random order."""
    rr, rand = [], []
    for key, z in molecule_z.items():
        row = pool.row_of.get(key)
        if z is None or row is None:
            rr.append(0.0)
            continue
        cand = pool_mod.window(pool, float(pool.neutral_mass[row]), ppm)
        scores = pool_mod.fp_dot(fp_packed[cand], z)
        rank = 1 + int((scores > scores[np.flatnonzero(cand == row)[0]]).sum())
        rr.append(1.0 / rank if rank <= config.TOPN else 0.0)
        rand.append(sum(1.0 / r for r in range(1, min(len(cand), config.TOPN) + 1)) / len(cand))
    return {"window_mrr": float(np.mean(rr)) if rr else float("nan"),
            "random_mrr": float(np.mean(rand)) if rand else float("nan"), "n": len(rr)}


def make_validator(enc, rows, molecule_ids, pool, fp_packed):
    targets = np.asarray([pool.row_of[m] for m in molecule_ids], dtype=np.int64)

    def validate(model) -> dict:
        z = fpnet.predict_logits(model, enc, rows)
        ok = ~np.isnan(z[:, 0])
        y = np.unpackbits(np.asarray(fp_packed[targets[ok]]), axis=1, count=model.nbits).astype(np.float32)
        bce = float(F.binary_cross_entropy_with_logits(torch.from_numpy(z[ok]), torch.from_numpy(y)))
        return {"val_bce": bce, **window_mrr(fpnet.average_by_molecule(z, molecule_ids), pool, fp_packed)}

    return validate


def train(model, enc, rows, target_rows, fp_packed, cfg: TrainConfig, validate=None, on_epoch_end=None, log=print) -> list:
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    total = cfg.max_steps or cfg.epochs * math.ceil(len(rows) / cfg.batch_size)
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    history, step, start = [], 0, time.time()
    for epoch in range(cfg.epochs):
        model.train()
        order = rng.permutation(len(rows))
        losses = []
        for lo in range(0, len(order), cfg.batch_size):
            if step >= total:
                break
            batch = np.sort(order[lo:lo + cfg.batch_size])
            inputs = fpnet.batch_inputs(enc, rows[batch], device)
            y = torch.as_tensor(np.unpackbits(np.asarray(fp_packed[target_rows[batch]]), axis=1, count=model.nbits),
                                dtype=torch.float32, device=device)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, total, cfg.warmup_steps, cfg.lr)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(*inputs)
            loss = F.binary_cross_entropy_with_logits(logits.float(), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
            step += 1
            if step % cfg.log_every == 0:
                log(f"step {step:,}/{total:,} loss {np.mean(losses[-cfg.log_every:]):.4f} "
                    f"{(time.time() - start) / step:.3f} s/step")
        record = {"epoch": epoch, "step": step, "train_loss": float(np.mean(losses)) if losses else float("nan"),
                  "seconds": round(time.time() - start)}
        if validate is not None:
            record.update(validate(model))
        history.append(record)
        log(str(record))
        if on_epoch_end is not None:
            on_epoch_end(model, record)
        if step >= total:
            break
    return history
```

`scripts/train_fpnet.py`:
```python
"""Train FPNet on the frozen training keys (run by the user; hours on the RTX 4060).

Usage (repo root):
  C:\\Users\\alher\\anaconda3\\envs\\casmi2026\\python.exe scripts/train_fpnet.py --out models/fpnet/all --max-steps 300   # speed probe
  ... --out models/fpnet/all --epochs 8
  ... --out models/fpnet/no_enveda180 --epochs 8 --exclude-lib enveda-180
Writes <out>/best.pt (best internal window MRR), <out>/last.pt and <out>/history.csv.
"""
import argparse
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src import fpnet, fpnet_data, fpnet_train, spectra_store  # noqa: E402
from src import pool as pool_mod  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--exclude-lib", action="append", default=[])
    args = parser.parse_args()

    cohorts = fpnet_data.load_cohorts()
    evaluation = {name: cohorts[name] for name in fpnet_data.EVALUATION_COHORTS}
    fpnet_data.assert_no_leak(set(cohorts["train"]) | set(cohorts["internal_val"]), evaluation)
    enc, rows_frame = spectra_store.open_store()
    pool = pool_mod.load_pool()
    fp_packed = pool_mod.load_fpnet_fingerprints()
    bits = np.load(fpnet_data.FPNET_DIR / "bits.npy")
    rows, targets = fpnet_train.training_rows(rows_frame, enc.n_peaks, set(cohorts["train"]), pool.row_of, args.exclude_lib)
    val_rows, val_ids = fpnet_train.validation_rows(rows_frame, enc.n_peaks, set(cohorts["internal_val"]))
    print(f"training spectra {len(rows):,}; validation spectra {len(val_rows):,} "
          f"({len(set(val_ids)):,} molecules); bits {len(bits):,}", flush=True)

    cfg = fpnet_train.TrainConfig(epochs=args.epochs, max_steps=args.max_steps, batch_size=args.batch_size, lr=args.lr)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = fpnet.FPNet(len(bits), d=cfg.d, layers=cfg.layers).to(device)
    fpnet.check_compatible(model, fp_packed)
    best = {"window_mrr": -1.0}
    extra = {"config": asdict(cfg), "exclude_libs": args.exclude_lib}

    def on_epoch_end(net, record):
        fpnet.save_checkpoint(args.out / "last.pt", net, bits, {**extra, **record})
        if record["window_mrr"] > best["window_mrr"]:
            best.update(record)
            fpnet.save_checkpoint(args.out / "best.pt", net, bits, {**extra, **record})

    history = fpnet_train.train(model, enc, rows, targets, fp_packed, cfg,
                                validate=fpnet_train.make_validator(enc, val_rows, val_ids, pool, fp_packed),
                                on_epoch_end=on_epoch_end, log=lambda m: print(m, flush=True))
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(args.out / "history.csv", index=False)
    print(f"best: {best}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `C:\Users\alher\anaconda3\envs\casmi2026\python.exe -m pytest tests/ -q`
Expected: all pass (the toy training test runs on CPU in well under a minute).

- [ ] **Step 5: Commit**

```bash
git add src/fpnet_train.py scripts/train_fpnet.py tests/test_fpnet_train.py
git commit -m "Add FPNet training, internal window-MRR validation and the training script"
```

---

### Task 6: Notebook 04, part 1 — speed probe and a first short training (user runs)

**Files:**
- Create: `notebooks/04_fpnet.ipynb`

Collaborative task: Claude writes the cells; the user runs them and pastes outputs; Claude fills the findings. No subagent runs this task.

- [ ] **Step 1: Write the notebook cells** (Spanish, four-part format; a plain-language "En sencillo" paragraph before each code cell)

Section `## 1. Preparación` — code:
```python
import sys
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src import fpnet_data, spectra_store
from src import pool as pool_mod

PY = r"C:\Users\alher\anaconda3\envs\casmi2026\python.exe"
cohorts = fpnet_data.load_cohorts()
enc, rows_frame = spectra_store.open_store()
pool = pool_mod.load_pool()
fp_packed = pool_mod.load_fpnet_fingerprints()
print({k: len(v) for k, v in cohorts.items()})
print(f"almacén: {len(enc):,} espectros; sin picos útiles: {(np.asarray(enc.n_peaks) == 0).mean():.3%}; "
      f"huellas de la base: {fp_packed.shape}")
```
Hallazgo buscado: sizes as Task 1 Step 6; spectra with no usable peaks a small share (< 2%); `fp_packed.shape == (726800, ceil(bits/8))`.

Section `## 2. Prueba de velocidad` — code:
```python
out = subprocess.run([PY, str(ROOT / "scripts/train_fpnet.py"), "--out", str(ROOT / "models/fpnet/probe"), "--max-steps", "300"],
                     capture_output=True, text=True, cwd=ROOT)
print(out.stdout[-3000:], out.stderr[-2000:])
```
Hallazgo buscado: s/step at step 300; project hours per epoch = s/step × training spectra / 256 / 3600. Pre-registered rule: if an epoch is > 3 h, the long training (Task 7) uses `--batch-size 512` if it fits in 8 GB, else Kaggle is considered with the user.

Section `## 3. Entrenamiento corto` — code:
```python
out = subprocess.run([PY, str(ROOT / "scripts/train_fpnet.py"), "--out", str(ROOT / "models/fpnet/short"), "--epochs", "1"],
                     capture_output=True, text=True, cwd=ROOT)
print(out.stdout[-4000:], out.stderr[-2000:])
print(pd.read_csv(ROOT / "models/fpnet/short/history.csv").to_string())
```
Hallazgo buscado (fijado antes de ejecutar): after 1 epoch `window_mrr` clearly above `random_mrr` (at least 2x) and `val_bce` below the first logged training loss. If not, stop and diagnose before Task 7 (systematic-debugging).

- [ ] **Step 2: Commit the notebook skeleton**

```bash
git add notebooks/04_fpnet.ipynb
git commit -m "Notebook 04: FPNet speed probe and short training cells"
```

- [ ] **Step 3 (user runs sections 1-3; Claude fills findings from the saved outputs) and commit**

```bash
git add notebooks/04_fpnet.ipynb README.md
git commit -m "Notebook 04: FPNet probe and short-training findings"
```

---

### Task 7: Channel 2 integration and harness support

**Files:**
- Modify: `src/channel2.py` (`Channel2Params.v`, `standardize`, `combined_score`, `fp_candidate_scores`, `rank_evidence`, `predict_channel2`)
- Modify: `src/class2eval.py` (`PreparedMolecule.fp`, `prepare_molecules`, `channel2_rr`, `score_arms`, `max_tanimoto_to`, `tanimoto_stratum`, `choose_v`)
- Test: `tests/test_channel2.py`, `tests/test_class2eval.py`

**Interfaces:**
- Consumes: `pool.fp_dot` (Task 2).
- Produces: `Channel2Params(..., v: float = 0.0)` (new last field); `channel2.standardize(x) -> np.ndarray`; `channel2.combined_score(lib, analog, params, fp_z=None)`; `channel2.fp_candidate_scores(cand, z, fp_packed) -> np.ndarray | None`; `channel2.rank_evidence(evidence, pool, index, lib_hits, params, exclude=frozenset(), z=None, fp_packed=None)`; `channel2.predict_channel2(query_df, pool, index, lib_predictions, params, exclude=frozenset(), fp_logits=None, fp_packed=None)`; `class2eval.prepare_molecules(evidence, lib_predictions, pool, index, exclude, fp_logits=None, fp_packed=None)`; `class2eval.score_arms(evidence, lib_predictions, pool, index, params, padding_table, exclude, fp_logits=None, fp_packed=None)`; `class2eval.TANIMOTO_BINS = (0.5, 0.7, 0.85)`; `class2eval.max_tanimoto_to(query_fps, reference_fps, chunk=20000, batch=8) -> np.ndarray`; `class2eval.tanimoto_stratum(values) -> np.ndarray` (labels `"<0.5"`, `"0.5-0.7"`, `"0.7-0.85"`, `">=0.85"`); `class2eval.choose_v(class2_rr: dict[float, np.ndarray], class1_delta: dict[float, float], floor=-0.005, seed=42) -> float`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_channel2.py`:
```python
def test_standardize_edge_cases():
    assert channel2.standardize(np.array([3.0])).tolist() == [0.0]
    assert channel2.standardize(np.array([2.0, 2.0, 2.0])).tolist() == [0.0, 0.0, 0.0]
    out = channel2.standardize(np.array([1.0, 2.0, 3.0]))
    assert np.isclose(out.mean(), 0.0) and np.isclose(out.std(), 1.0)
    assert channel2.standardize(np.zeros(0)).shape == (0,)


def test_fpnet_term_reorders_only_when_v_is_positive(tmp_path):
    pool, index, query = _setup(tmp_path)
    fp_packed = np.packbits(np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 1, 1]], np.uint8), axis=1)  # R, X, Y
    z = np.array([-5.0, 5.0, 5.0, 5.0], np.float32)  # favours Y's bits
    base = channel2.Channel2Params(w=1.0)
    evidence = channel2.gather_evidence(query, pool, index, base)
    assert channel2.rank_evidence(evidence, pool, index, {}, base, z=z, fp_packed=fp_packed)[0] == "X"
    tilted = channel2.Channel2Params(w=1.0, v=10.0)
    assert channel2.rank_evidence(evidence, pool, index, {}, tilted, z=z, fp_packed=fp_packed)[0] == "Y"
    assert channel2.rank_evidence(evidence, pool, index, {}, tilted, z=None, fp_packed=fp_packed)[0] == "X"
    gated = channel2.Channel2Params(w=1.0, v=10.0, gate_tau=0.5)
    assert channel2.rank_evidence(evidence, pool, index, {"X": 0.9}, gated, z=z, fp_packed=fp_packed)[0] == "X"
```
(Check `_setup`'s pool row order before relying on `[R, X, Y]`: it saves R 186, X 200, Y 200.0005, sorted by mass, so rows are R, X, Y. The existing test `test_analog_evidence_ranks_the_analog_like_candidate_first` confirms X wins without FPNet.)

Append to `tests/test_class2eval.py`, inside the existing `test_fast_channel2_rr_matches_score_arms_across_params` pattern as a new test:
```python
def test_fast_channel2_rr_matches_score_arms_with_the_fpnet_term(tmp_path):
    frame = pd.DataFrame(
        {
            "inchikey14": ["A1", "A2", "T", "D1", "D2"],
            "smiles": ["a1", "a2", "t", "d1", "d2"],
            "neutral_mass": [150.0, 260.0, 200.0, 200.0001, 200.0003],
            "source": ["train", "train", "coconut", "coconut", "coconut"],
        }
    )
    fps = np.stack([_fp_bits({1, 2, 3}), _fp_bits({7, 8}), _fp_bits({1, 2, 3, 4}), _fp_bits({7, 8, 9}), _fp_bits({20})])
    pool_mod.save_pool(frame, fps, tmp_path)
    pool = pool_mod.load_pool(tmp_path)
    index = analogs.AnalogIndex(
        np.array(["A1", "A2"], dtype=object), np.array([150.0, 260.0]),
        fastsim.pack_spectra([np.array([1.0]), np.array([1.0])], [np.array([1.0]), np.array([1.0])]),
        pool.fingerprints[[pool.row_of["A1"], pool.row_of["A2"]]],
    )
    ev = channel2.MoleculeEvidence(200.0, pool_mod.window(pool, 200.0, 8.5), np.array([1, 0], dtype=np.int64), np.array([0.9, 0.6]))
    evidence = {"T": ev, "U": ev}
    lib = {"T": [("D2", 0.3), ("A2", 0.25)], "U": []}
    rng = np.random.default_rng(0)
    fp_packed = np.packbits(rng.integers(0, 2, size=(5, 12)).astype(np.uint8), axis=1)
    fp_logits = {"T": rng.normal(size=12).astype(np.float32), "U": None}
    padding = pd.DataFrame({"inchikey14": ["X"], "neutral_mass": [200.0]})
    prepared = class2eval.prepare_molecules(evidence, lib, pool, index, frozenset(), fp_logits, fp_packed)
    for params in [
        channel2.Channel2Params(v=0.0, w=4.0),
        channel2.Channel2Params(v=0.5, w=4.0),
        channel2.Channel2Params(v=8.0, w=1.0, sim_power=1.0),
        channel2.Channel2Params(v=8.0, w=16.0, gate_tau=0.2),
    ]:
        slow = class2eval.score_arms(evidence, lib, pool, index, params, padding, frozenset(), fp_logits, fp_packed)
        expected = slow.loc[slow["arm"] == "channel2", "rr"].to_numpy()
        assert np.allclose(class2eval.channel2_rr(prepared, params), expected), params


def test_max_tanimoto_and_strata():
    q = np.stack([_fp_bits({1, 2}), _fp_bits({9})])
    ref = np.stack([_fp_bits({1, 2, 3, 4}), _fp_bits({1, 2}), _fp_bits({5})])
    assert np.allclose(class2eval.max_tanimoto_to(q, ref, chunk=2, batch=1), [1.0, 0.0])
    assert class2eval.tanimoto_stratum(np.array([0.1, 0.5, 0.7, 0.85, 1.0])).tolist() == ["<0.5", "0.5-0.7", "0.7-0.85", ">=0.85", ">=0.85"]


def test_choose_v_prefers_the_smallest_v_not_significantly_worse():
    n = 400
    rng = np.random.default_rng(0)
    base = rng.uniform(0, 1, n)
    wiggle = np.tile([1.0, -1.0], n // 2)  # zero-mean per-molecule noise, so paired CIs are not degenerate
    rr = {0.0: base, 1.0: base + 0.10 + 0.05 * wiggle, 2.0: base + 0.1001, 4.0: base + 0.2}
    # v=4 best but fails the Class-1 floor; v=2 is the admissible best; v=1 is not significantly worse -> 1
    assert class2eval.choose_v(rr, {0.0: 0.0, 1.0: -0.001, 2.0: -0.002, 4.0: -0.01}) == 1.0
    # FPNet adds nothing: v=0 is not significantly worse than the best -> 0 (B negative)
    flat = {0.0: base, 1.0: base + 0.001 * wiggle}
    assert class2eval.choose_v(flat, {0.0: 0.0, 1.0: 0.0}) == 0.0
    # a clear, consistent gain is kept
    assert class2eval.choose_v({0.0: base, 1.0: base + 0.05}, {0.0: 0.0, 1.0: 0.0}) == 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `C:\Users\alher\anaconda3\envs\casmi2026\python.exe -m pytest tests/test_channel2.py tests/test_class2eval.py -q`
Expected: FAIL (`v` unknown, `standardize` / `max_tanimoto_to` / `choose_v` missing, unexpected keyword arguments).

- [ ] **Step 3: Implement**

In `src/channel2.py`:
- Add `v: float = 0.0` as the last field of `Channel2Params` (keeps `SHIPPED_PARAMS` unchanged, v = 0).
- Replace `combined_score` and add helpers:
```python
def standardize(x: np.ndarray) -> np.ndarray:
    """(x - mean) / sd within one molecule's candidates; zeros when there is
    one candidate or no spread (FPNet spec, Section 3)."""
    x = np.asarray(x, dtype=np.float64)
    sd = x.std() if len(x) > 1 else 0.0
    return (x - x.mean()) / sd if sd > 1e-9 else np.zeros(len(x))


def combined_score(lib: np.ndarray, analog: np.ndarray, params: Channel2Params, fp_z: np.ndarray | None = None) -> np.ndarray:
    """lib + w * analog (+ v * fp_z), except candidates with lib >= gate_tau,
    which score GATE_BONUS + lib (above every ungated candidate, ordered by lib)."""
    score = lib + params.w * analog
    if fp_z is not None and params.v:
        score = score + params.v * fp_z
    return np.where(lib >= params.gate_tau, GATE_BONUS + lib, score)


def fp_candidate_scores(cand: np.ndarray, z, fp_packed) -> np.ndarray | None:
    if z is None or fp_packed is None:
        return None
    return pool_mod.fp_dot(fp_packed[cand], z)
```
- `rank_evidence(..., exclude=frozenset(), z=None, fp_packed=None)`: after `lib = ...`, add
```python
    fp = fp_candidate_scores(cand, z, fp_packed)
    score = combined_score(lib, analog, params, None if fp is None else standardize(fp))
```
- `predict_channel2(..., exclude=frozenset(), fp_logits=None, fp_packed=None)`: pass `z=(fp_logits or {}).get(molecule_id), fp_packed=fp_packed` to `rank_evidence`.

In `src/class2eval.py`:
- `PreparedMolecule`: add last field `fp: np.ndarray | None = None`.
- `prepare_molecules(evidence, lib_predictions, pool, index, exclude, fp_logits=None, fp_packed=None)`: pass `fp=channel2.fp_candidate_scores(cand, (fp_logits or {}).get(truth), fp_packed)` to `PreparedMolecule`.
- `channel2_rr`: replace the score line with
```python
        fp_z = None if mol.fp is None else channel2.standardize(mol.fp)
        score = channel2.combined_score(mol.lib, analog, params, fp_z)
```
- `score_arms(..., exclude, fp_logits=None, fp_packed=None)`: the channel2 arm calls `channel2.rank_evidence(ev, pool, index, dict(lib_predictions.get(truth, [])), params, exclude, z=(fp_logits or {}).get(truth), fp_packed=fp_packed)`.
- Add:
```python
TANIMOTO_BINS = (0.5, 0.7, 0.85)
STRATUM_LABELS = np.array(["<0.5", "0.5-0.7", "0.7-0.85", ">=0.85"], dtype=object)


def max_tanimoto_to(query_fps: np.ndarray, reference_fps: np.ndarray, chunk: int = 20000, batch: int = 8) -> np.ndarray:
    """Each query's highest Tanimoto to any reference fingerprint (packed
    Morgan-2048), in bounded memory: `batch` queries x `chunk` references."""
    best = np.zeros(len(query_fps))
    for q in range(0, len(query_fps), batch):
        for r in range(0, len(reference_fps), chunk):
            sims = pool_mod.tanimoto(np.asarray(query_fps[q:q + batch]), np.asarray(reference_fps[r:r + chunk]))
            best[q:q + batch] = np.maximum(best[q:q + batch], sims.max(axis=1))
    return best


def tanimoto_stratum(values) -> np.ndarray:
    return STRATUM_LABELS[np.digitize(np.asarray(values, dtype=np.float64), TANIMOTO_BINS)]


def choose_v(class2_rr: dict, class1_delta: dict, floor: float = -0.005, seed: int = config.RANDOM_STATE) -> float:
    """FPNet spec Section 4 rules 1-3: admissible = Class-1 delta >= floor;
    best = highest mean Class-2 RR; return the smallest admissible v whose
    paired (per-molecule) 95% CI of (v - best) is not entirely below 0.
    v = 0 wins whenever FPNet adds nothing significant (rule 4: B negative)."""
    admissible = sorted(v for v in class2_rr if class1_delta[v] >= floor)
    best = max(admissible, key=lambda v: (float(np.mean(class2_rr[v])), -v))
    for v in admissible:
        _low, high = evaluate.paired_bootstrap_ci(np.asarray(class2_rr[v]) - np.asarray(class2_rr[best]), random_state=seed)
        if v == best or high >= 0:
            return v
    return best
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `C:\Users\alher\anaconda3\envs\casmi2026\python.exe -m pytest tests/ -q`
Expected: all pass, including every pre-existing Channel 2 / harness test (v defaults to 0, so behaviour is unchanged).

- [ ] **Step 5: Commit**

```bash
git add src/channel2.py src/class2eval.py tests/test_channel2.py tests/test_class2eval.py
git commit -m "Add the FPNet term to Channel 2 and v-selection / Tanimoto-strata harness support"
```

---

### Task 8: Long trainings, v selection and report gates (user runs; notebook 04 part 2)

**Files:**
- Modify: `notebooks/04_fpnet.ipynb`
- Modify: `README.md`

Collaborative task: Claude writes cells, the user runs, Claude fills findings. The long trainings are started by the user from a terminal (hours).

- [ ] **Step 1 (user runs, terminal):**
```
C:\Users\alher\anaconda3\envs\casmi2026\python.exe scripts/train_fpnet.py --out models/fpnet/all --epochs 8
C:\Users\alher\anaconda3\envs\casmi2026\python.exe scripts/train_fpnet.py --out models/fpnet/no_enveda180 --epochs 8 --exclude-lib enveda-180
```
(`--epochs` / `--batch-size` as set by the Task 6 speed rule.)

- [ ] **Step 2: Write notebook cells** — section `## 4. Curvas de entrenamiento` (read both `history.csv`, table per epoch: `train_loss`, `val_bce`, `window_mrr`, `random_mrr`); section `## 5. Evidencias con FPNet`:
```python
import importlib, time
from src import analogs, candidates, channel1, channel2, class2eval, config, data, features, fpnet, submission

TRAIN = config.TRAIN_PARQUET
meta = data.load_metadata(TRAIN)
counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
SPEC_COLS = ["inchikey14", "precursor_mz", "adduct", "instrument_type", "ionization_mode", "collision_energy_ev",
             "ms2_mzs", "ms2_normalized_intensities"]
WIDEST = channel2.Channel2Params(analog_window_da=200.0, n_analog=200)
models = {name: fpnet.load_checkpoint(ROOT / f"models/fpnet/{name}/best.pt", "cuda")[0] for name in ("all", "no_enveda180")}


def collect(held_out, query_libs, keep_ref, check_leaks=True, draws=5, query_pool=None):
    """Notebook 03's collect() plus per-molecule FPNet logits for every model."""
    held = set(held_out)
    if query_pool is None:
        query_pool = meta.index[meta["inchikey14"].isin(held) & meta["ingest_lib"].isin(query_libs)]
    draw_rows = [class2eval.sample_query_rows(meta, query_pool, counts, seed=d) for d in range(draws)]
    all_query = pd.Index(np.unique(np.concatenate([r.to_numpy() for r in draw_rows])))
    query_df = data.load_rows_by_position(TRAIN, all_query, columns=SPEC_COLS)
    query_df["molecule_id"] = query_df["inchikey14"]
    query_mass = features.neutral_mass(query_df["precursor_mz"].to_numpy(), query_df["adduct"].to_numpy())
    ref_meta = meta.loc[keep_ref]
    ref_mass = features.neutral_mass(ref_meta["precursor_mz"].to_numpy(), ref_meta["adduct"].to_numpy())
    ok = ~np.isnan(ref_mass)
    order = np.argsort(ref_mass[ok], kind="stable")
    lib_rows = ref_meta.index[ok][order][candidates.reachable_row_mask(ref_mass[ok][order], query_mass, 8.5)]
    library = candidates.build_reference_library(data.load_rows_by_position(TRAIN, lib_rows, columns=SPEC_COLS), entropy_weight=True)
    index = analogs.build_analog_index(data.load_rows_by_position(TRAIN, analogs.representative_rows(ref_meta), columns=SPEC_COLS), pool)
    encoded = spectra_store.encode_rows(query_df)
    row_z = {name: fpnet.predict_logits(m, encoded) for name, m in models.items()}
    position = pd.Series(np.arange(len(query_df)), index=query_df.index)
    runs = []
    for d, rows in enumerate(draw_rows):
        q = query_df.loc[rows]
        lib_pred = channel1.predict_channel1(q, library)
        if check_leaks:
            leaks = class2eval.check_no_leaks(lib_pred, index, held)
            assert not leaks["lib_leaks"] and not leaks["analog_leaks"], leaks
        evidence = {mid: channel2.gather_evidence(g, pool, index, WIDEST) for mid, g in q.groupby("molecule_id")}
        pos = position[rows].to_numpy()
        fp_logits = {name: fpnet.average_by_molecule(z[pos], q["molecule_id"].to_numpy(dtype=object)) for name, z in row_z.items()}
        runs.append({"lib": lib_pred, "evidence": evidence, "fp": fp_logits, "realized_mean": q.groupby("molecule_id").size().mean()})
        print(f"sorteo {d}: {len(evidence)} moléculas, {runs[-1]['realized_mean']:.2f} espectros/molécula", flush=True)
    return runs, index, submission.structure_mass_table(meta.loc[keep_ref])


tuning = cohorts["tuning"]
tuning_runs, tuning_index, _ = collect(tuning, class2eval.TUNING_LIBS, keep_ref=~meta["inchikey14"].isin(set(tuning)))
tuning_exclude = class2eval.pool_exclusions(set(tuning), pool)
split_keys, split_query, split_keep = class2eval.class1_split(meta, tuning)
dd_keys, dd_query_pool, dd_keep, _ = class2eval.dedup_class1_references(
    meta, split_keys, split_query, split_keep,
    lambda rows: data.load_rows_by_position(TRAIN, rows, columns=["ms2_mzs", "ms2_normalized_intensities"]))
tuning1_runs, tuning1_index, _ = collect(dd_keys, class2eval.TUNING_LIBS, keep_ref=dd_keep, check_leaks=False, query_pool=dd_query_pool)
```
Section `## 6. Elección de v y del modelo` (rules of spec Section 4, written in the markdown before the cell):
```python
V_GRID = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
choice = {}
for name in models:
    c2 = {v: np.zeros(0) for v in V_GRID}
    per_draw2, per_draw1 = {v: [] for v in V_GRID}, {v: [] for v in V_GRID}
    for run in tuning_runs:
        prep = class2eval.prepare_molecules(run["evidence"], run["lib"], pool, tuning_index, tuning_exclude, run["fp"][name], fp_packed)
        for v in V_GRID:
            per_draw2[v].append(class2eval.channel2_rr(prep, dataclasses.replace(channel2.SHIPPED_PARAMS, v=v)))
    for run in tuning1_runs:
        prep = class2eval.prepare_molecules(run["evidence"], run["lib"], pool, tuning1_index, frozenset(), run["fp"][name], fp_packed)
        base = class2eval.channel1_rr(run["evidence"], run["lib"])
        for v in V_GRID:
            per_draw1[v].append((class2eval.channel2_rr(prep, dataclasses.replace(channel2.SHIPPED_PARAMS, v=v)) - base).mean())
    class2_rr = {v: np.mean(per_draw2[v], axis=0) for v in V_GRID}   # per molecule, mean over draws
    class1_delta = {v: float(np.mean(per_draw1[v])) for v in V_GRID}
    v = class2eval.choose_v(class2_rr, class1_delta)
    choice[name] = {"v": v, "class2": float(class2_rr[v].mean()), "class1_delta": class1_delta[v]}
    print(name, pd.DataFrame({"class2": {k: x.mean() for k, x in class2_rr.items()}, "class1_delta": class1_delta}).round(4).to_string())
winner = max(choice, key=lambda n: choice[n]["class2"])
best_v = choice[winner]["v"]
print(choice, "->", winner, best_v)
```
(`import dataclasses` in the cell. The tuning draws' molecule order is identical across draws because evidence keys come from the same sorted groupby, so averaging per molecule over draws is valid; assert `list(run["evidence"])` is equal across runs before averaging.)

Section `## 7. Grupos de informe (una sola mirada)` — only if `best_v > 0`:
```python
params = dataclasses.replace(channel2.SHIPPED_PARAMS, v=best_v)
ra = cohorts["report_a"]; rb = cohorts["report_b"]
results = {}
for label, keys, libs, keep, excl_fn, leaks in [
    ("A clase 2", ra, (class2eval.REPORT_LIB,), ~meta["inchikey14"].isin(set(ra)), lambda k: class2eval.pool_exclusions(set(k), pool), True),
    ("B clase 2", rb, class2eval.REPORT_B_LIBS, ~meta["inchikey14"].isin(set(rb)), lambda k: class2eval.pool_exclusions(set(k), pool), True),
    ("A clase 1", ra, (class2eval.REPORT_LIB,), meta["ingest_lib"] != class2eval.REPORT_LIB, lambda k: frozenset(), False),
]:
    runs, index, padding = collect(keys, libs, keep_ref=keep, check_leaks=leaks)
    excl = excl_fn(keys)
    scored = []
    for run in runs:
        base = class2eval.score_arms(run["evidence"], run["lib"], pool, index, channel2.SHIPPED_PARAMS, padding, excl)
        new = class2eval.score_arms(run["evidence"], run["lib"], pool, index, params, padding, excl, run["fp"][winner], fp_packed)
        scored.append(pd.concat([base[base.arm == "channel2"].assign(arm="channel2"), new[new.arm == "channel2"].assign(arm="fpnet")]))
    per_mol = pd.concat(scored).groupby(["molecule", "arm"], as_index=False)["rr"].mean()
    g = class2eval.gate(per_mol, candidate="fpnet", baseline="channel2", noise_floor=-np.inf)
    results[label] = g
    wide = per_mol.pivot_table(index="molecule", columns="arm", values="rr")
    strata = class2eval.tanimoto_stratum(class2eval.max_tanimoto_to(
        pool.fingerprints[[pool.row_of[k] for k in wide.index]],
        pool.fingerprints[np.sort([pool.row_of[k] for k in cohorts["train"] if k in pool.row_of])]))
    print(label, g, "\n", wide.assign(estrato=strata).groupby("estrato")[["channel2", "fpnet"]].agg(["mean", "size"]).round(4).to_string())
ship = (results["A clase 2"]["ci_low"] > 0
        and results["B clase 2"]["mean"] >= 0 and results["B clase 2"]["ci_high"] >= 0
        and results["A clase 1"]["ci_high"] >= 0)
print("SE ENVÍA:", ship)
```
(Before running this cell, re-check `class2eval.gate`'s signature: `gate(per_molecule, candidate, baseline, noise_floor, seed)`; `noise_floor=-np.inf` makes `passed` equal to `ci_low > 0`, matching the spec's rule for report A.)

- [ ] **Step 3: Commit the cells, then (user runs) fill the findings; record in README the chosen model and v, each gate's mean and CI, and — if shipping — the pre-registered LB prediction:** expected LB change = `0.17 × Δ_classA1 + s × Δ_classA2` for `s ∈ {0.18, 0.45}` (report both ends), written **before** Task 10's submission.

```bash
git add notebooks/04_fpnet.ipynb README.md
git commit -m "Notebook 04: FPNet v selection and report-cohort gates"
```

If `best_v == 0` or `ship` is False: record B as negative in README (with numbers) and stop before Task 9; discuss next steps with the user.

---

### Task 9: Submission with FPNet (code, packaging, Kaggle kernel)

**Files:**
- Modify: `src/submission.py` (`build_channel2_submission` gains `fpnet_checkpoint`)
- Modify: `src/channel2.py` (`SHIPPED_PARAMS` gets the chosen `v`, docstring updated with the Task 8 numbers)
- Create: `kaggle/fpnet_submission/fpnet_submission.py`, `kaggle/fpnet_submission/kernel-metadata.json`, `kaggle/fpnet_dataset/dataset-metadata.json`
- Modify: `kaggle/README.md`
- Test: `tests/test_submission.py`

**Interfaces:**
- Consumes: `fpnet.load_checkpoint`, `fpnet.check_compatible`, `fpnet.predict_logits`, `fpnet.average_by_molecule`, `spectra_store.encode_rows`, `pool.load_fpnet_fingerprints`, `channel2.predict_channel2(..., fp_logits, fp_packed)`.
- Produces: `submission.build_channel2_submission(train_path, test_path, pool_dir, params=None, ppm_window=8.5, topn=25, log=print, fpnet_checkpoint: Path | None = None)`; raises `FileNotFoundError` when `params.v > 0` and `fpnet_checkpoint` is None or missing, and `ValueError` on a bits mismatch.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_submission.py`; reuse the fixture of `test_build_channel2_submission_end_to_end` by extracting it into a helper `_channel2_fixture(tmp_path)` that writes train/test/pool and returns the paths — move the existing body there without changing its asserts)
```python
def test_channel2_submission_with_v_requires_weights(tmp_path):
    train, test, pool_dir = _channel2_fixture(tmp_path)
    params = dataclasses.replace(channel2.SHIPPED_PARAMS, v=1.0)
    with pytest.raises(FileNotFoundError):
        submission.build_channel2_submission(train, test, pool_dir, params=params, topn=3, log=lambda _m: None)
    with pytest.raises(FileNotFoundError):
        submission.build_channel2_submission(train, test, pool_dir, params=params, topn=3, log=lambda _m: None,
                                             fpnet_checkpoint=tmp_path / "missing.pt")


def test_channel2_submission_runs_with_a_tiny_fpnet(tmp_path):
    train, test, pool_dir = _channel2_fixture(tmp_path)
    model = fpnet.FPNet(8, d=16, layers=1, heads=2)
    fpnet.save_checkpoint(tmp_path / "w.pt", model, np.arange(8))
    np.save(pool_dir / pool_mod.FPNET_FP_FILE, np.zeros((3, 1), np.uint8))
    params = dataclasses.replace(channel2.SHIPPED_PARAMS, v=1.0)
    result = submission.build_channel2_submission(train, test, pool_dir, params=params, topn=3, log=lambda _m: None,
                                                  fpnet_checkpoint=tmp_path / "w.pt")
    assert result["molecule_id"].tolist() == ["m1", "m2", "m3"]
    assert result.loc[0, "smiles"].split(";")[0] == "CCO"  # confident library match stays first
    np.save(pool_dir / pool_mod.FPNET_FP_FILE, np.zeros((3, 2), np.uint8))
    with pytest.raises(ValueError):
        submission.build_channel2_submission(train, test, pool_dir, params=params, topn=3, log=lambda _m: None,
                                             fpnet_checkpoint=tmp_path / "w.pt")
```
(imports needed at the top of the test file: `dataclasses`, `pytest`, `from src import channel2, fpnet`, `from src import pool as pool_mod`.)

- [ ] **Step 2: Run tests to verify they fail**

Run: `C:\Users\alher\anaconda3\envs\casmi2026\python.exe -m pytest tests/test_submission.py -q`
Expected: FAIL (unexpected keyword `fpnet_checkpoint`; `_channel2_fixture` missing until extracted).

- [ ] **Step 3: Implement** — in `build_channel2_submission`, after loading the pool:
```python
    fp_logits = fp_packed = None
    if params.v:
        if fpnet_checkpoint is None or not Path(fpnet_checkpoint).exists():
            raise FileNotFoundError(f"params.v = {params.v} needs FPNet weights; got {fpnet_checkpoint}")
        import torch  # only the FPNet path needs torch

        from src import fpnet, spectra_store

        model, _bits = fpnet.load_checkpoint(fpnet_checkpoint, "cuda" if torch.cuda.is_available() else "cpu")
        fp_packed = pool_mod.load_fpnet_fingerprints(pool_dir)
        fpnet.check_compatible(model, fp_packed)
        z = fpnet.predict_logits(model, spectra_store.encode_rows(test_df))
        fp_logits = fpnet.average_by_molecule(z, test_df["molecule_id"].to_numpy(dtype=object))
        log(f"fpnet: logits for {sum(v is not None for v in fp_logits.values()):,} molecules")
    ranked = channel2.predict_channel2(test_df, pool, index, lib_predictions, params, fp_logits=fp_logits, fp_packed=fp_packed)
```
Set `channel2.SHIPPED_PARAMS = Channel2Params(analog_window_da=200.0, n_analog=100, sim_power=1.0, w=16.0, gate_tau=0.8, v=<best_v>)` and update its docstring with Task 8's gate numbers; update `test_shipped_channel2_params_are_the_exploratory_third_run_choice` accordingly (rename to `test_shipped_channel2_params`).

Kaggle kernel `kaggle/fpnet_submission/fpnet_submission.py`: copy `kaggle/channel2_submission/channel2_submission.py` and change the call to
```python
frame = submission.build_channel2_submission(
    find_one("train.parquet"), find_one("test.parquet"), find_one("pool.parquet").parent,
    log=lambda message: print(f"[{time.time() - start:7.1f}s] {message}", flush=True),
    fpnet_checkpoint=find_one("best.pt"),
)
```
`kaggle/fpnet_submission/kernel-metadata.json`: as channel2's with `"id": "alherma7/casmi2026-fpnet-submission"`, `"title": "casmi2026-fpnet-submission"`, `"code_file": "fpnet_submission.py"`, `"enable_gpu": true`, `"dataset_sources": ["alherma7/casmi2026-src", "alherma7/casmi2026-pool", "alherma7/casmi2026-fpnet"]`.
`kaggle/fpnet_dataset/dataset-metadata.json`: `{"title": "casmi2026-fpnet", "id": "alherma7/casmi2026-fpnet", "licenses": [{"name": "other"}]}` (weights trained on competition data: private).
`kaggle/README.md`: add an "FPNet" section with the staging commands (src re-version; pool new version including `fp_fpnet.npy`; `kaggle datasets create` for `casmi2026-fpnet` with `best.pt`; `kaggle kernels push -p kaggle/fpnet_submission`), using a relative staging dir (the CLI breaks on absolute Windows paths).

- [ ] **Step 4: Run tests to verify they pass**

Run: `C:\Users\alher\anaconda3\envs\casmi2026\python.exe -m pytest tests/ -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/submission.py src/channel2.py tests/test_submission.py kaggle/
git commit -m "Ship FPNet in the Channel 2 submission; fail hard without weights"
```

---

### Task 10: Kaggle submission and the public-weights reference (asks the user)

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Ask the user**, then upload in this order (URLs shared after each): `casmi2026-src` new version (includes `39723e6`); `casmi2026-pool` new version with `fp_fpnet.npy`; `casmi2026-fpnet` (create, private) with `models/fpnet/<winner>/best.pt`; `kaggle kernels push -p kaggle/fpnet_submission`; wait for `kaggle kernels status alherma7/casmi2026-fpnet-submission` = complete; check the log (FPNet logits for ~400 molecules, runtime) and the output's guesses per molecule.
- [ ] **Step 2: Ask the user**, then `kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k alherma7/casmi2026-fpnet-submission -f submission.csv -v <version> -m "Channel 1 + 2 + FPNet v=<v>"`. Record the public LB next to Task 8's pre-registered prediction in README and say whether the prediction held.
- [ ] **Step 3: Public-weights reference.** `kaggle kernels pull haideptry/0-339-top-1-4-channel-transformer-analog-ensemble -p <scratch> -m` to read its `dataset_sources`; find the dataset holding `fp_*.pt` and `fp_bits.npy`; download it to `models/fpnet/public/` (ask first). Build `fp_public.npy` with `scripts/build_fpnet_fingerprints.py --bits models/fpnet/public/fp_bits.npy --out-name fp_public.npy`; confirm `load_checkpoint` loads a single (non-"merged") public checkpoint and `check_compatible` passes against `fp_public.npy`. Its licence must allow use before any submission: record it in `RESOURCES.md`. Then (ask the user) one submission with the same kernel pointed at the public checkpoint and `fp_public.npy` (a kernel variant `kaggle/fpnet_public_reference/` passing `name="fp_public.npy"` to `pool.load_fpnet_fingerprints` through a new `fpnet_fp_name` argument of `build_channel2_submission`, with a test), same `v`. Record the LB gap in README.
- [ ] **Step 4: Commit**

```bash
git add README.md RESOURCES.md kaggle/
git commit -m "Record the FPNet submission and the public-weights reference on the LB"
```
