# Channel 2 (sub-project A): Candidate Pool + Analog Propagation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> **Project override:** notebook tasks (7-8) are collaborative — Claude writes cells, the user runs them and pastes outputs, Claude fills findings. No subagent runs notebook cells.

**Goal:** Add a candidate pool (COCONUT + train structures) and analog-propagation ranking so molecules without a reference spectrum get real candidates, validate it on a leak-free Class-2 harness, and ship it as a Kaggle submission that beats 0.151.

**Architecture:** An offline RDKit script builds a mass-sorted pool with packed Morgan fingerprints. At inference, each test molecule's candidates are the pool structures within ±8.5 ppm; each candidate is scored `lib + w × max_a Tanimoto(candidate, a) × sim(query, a)^p` over the top-N train "analogs" whose representative spectrum best matches the query (plain or mass-shifted entropy similarity, computed by numba). Everything numeric runs without RDKit or matchms.

**Tech Stack:** Python 3.11, numpy 2.4.6, pandas 3.0.5, pyarrow, numba 0.67.0, RDKit 2026.03.3 (offline only), pytest. Env python: `C:\Users\alher\anaconda3\envs\casmi2026\python.exe` (the PATH python is a broken base Anaconda — never use it). All commands below write it as `$PY`.

**Spec:** `docs/superpowers/specs/2026-09-23-channel2-analog-retrieval-design.md`

## Global Constraints

- Pool = COCONUT 2.0 (deduplicated by `inchikey14`) + train structures not in COCONUT. No PubChem in this plan.
- `PPM_WIN` = 8.5; `ANALOG_WIN` = 200 Da; `N_ANALOG` = 100; `SIM_POWER` = 4.0 — starting values, all re-validated on the tuning cohort.
- Final score = `lib + w × analog`; tie-break by smaller absolute mass error.
- Fingerprints: Morgan radius 2, 2048 bits, packed to 256 bytes per structure.
- RDKit version for the pool build: 2026.03.3 (the metric's pinned version).
- Tuning cohort ≈ 1,500 molecules from riken, massbank, mona, msdial, gnps, **excluding** every `enveda-np-examples` structure. Report cohort = the 250 `enveda-np-examples` molecules; nothing is tuned on it.
- Class-2 condition: remove **all** spectra of held-out molecules from **every** reference (Channel 1 library and analog representatives).
- Pool-membership trap: a held-out truth counts as present only if its pool `source == "coconut"`; report the truth-always-present variant alongside.
- Leak checks (evaluation invalid if either fails): Channel 1 returns no hit for the truth; no held-out key among analog representatives.
- Spectra per molecule: resample each held-out molecule to the visible test's count distribution (mean 3.03, 1-9), 5 draws; report the sampler's realized mean.
- Gate (fixed before running): on the report cohort, per-molecule paired delta (Channel 1 + 2 minus Channel 1 + padding, averaged over draws) must have a 95% bootstrap CI entirely above 0 **and** a mean above 0.0118. Class-1 regression check: on `enveda-np-examples` under the Class-1 condition (only its own spectra removed), the paired CI must not lie entirely below 0.
- **Deviation from spec 2.5 (flagged for review):** the Class-1 regression check runs on `enveda-np-examples` under the Class-1 condition (Channel 1's own report set, MRR@25 0.9309 in Channel 1 Task 9) instead of the Channel 1 support cohort (0.6995): the support cohort's sampling lives in notebook 02's cells, not in `src/`, and np-examples is the more test-like set.
- Runtime must fit well inside 9 h on Kaggle's 4 CPU cores.
- Never load the real `data/raw/train.parquet` in Claude's own smoke scripts beyond `data.load_metadata` + `data.load_rows_by_position` on a few thousand rows, and only after asking the user (their Jupyter kernel may be running).
- Every Kaggle upload, kernel push and submission is announced to the user and approved first, with the kaggle.com link given afterwards.
- Notebook prose in Spanish, four-part format (Qué analizamos / Qué hallazgo buscamos / Qué hallazgo hemos encontrado / Qué significa para el proyecto).

## Review Focus

1. **Padding leak in the harness:** the nearest-mass padding table must not contain held-out structures, or arm (i) finds the truth by mass alone and the baseline is inflated. Test in Task 6.
2. **Object-dtype membership at scale:** `inchikey14` arrays are numpy `object`; `np.isin` on them is quadratic (the Task 9 incident). Every membership check uses Python sets or pandas `isin`. Timed test in Task 6.
3. **Molecule with no usable spectrum** (all adducts outside `config.ADDUCTS`, or every spectrum empty after cleaning): no crash; it gets no candidates and falls through to padding / `CCO`. Tests in Tasks 5 and 9.
4. **No analog in the window, or all analog similarities 0:** analog scores are all zero, ranking falls back to `lib`, then mass error. Test in Task 5.
5. **Awkward pool inputs** (multi-fragment salts, charged species, unparsable SMILES, duplicate keys): the build counts them, keeps the largest fragment, skips unparsable ones, deduplicates. Tests in Task 3.

---

### Task 1: numba entropy similarity (`src/fastsim.py`) + speed probe

**Files:**
- Create: `src/fastsim.py`
- Test: `tests/test_fastsim.py`

**Interfaces:**
- Consumes: `similarity.entropy_similarity(query_mz, query_probs, ref_mz, ref_probs, tolerance) -> float` (reference implementation).
- Produces:
  - `PeakStore(offsets: np.ndarray[int64], mz: np.ndarray[float64], probs: np.ndarray[float64])`, `len(store)` = number of spectra.
  - `pack_spectra(mzs: list[np.ndarray], probs: list[np.ndarray]) -> PeakStore`
  - `entropy_similarity_nb(qmz, qp, rmz, rp, tolerance: float, shift: float) -> float` (numba)
  - `score_many(query_mz, query_probs, store: PeakStore, idx: np.ndarray, shifts: np.ndarray | None = None, tolerance: float = 0.01) -> np.ndarray[float64]`: for each `idx[k]`, max(plain, shifted-by-`shifts[k]`) similarity; the shifted variant is skipped when `|shift| < 0.001`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_fastsim.py
import numpy as np

from src import fastsim, similarity


def _random_clean_spectrum(rng, n_peaks):
    mz = np.sort(rng.uniform(50.0, 500.0, n_peaks))
    raw = rng.uniform(0.01, 1.0, n_peaks)
    return similarity.clean_spectrum(mz, raw)


def test_matches_reference_implementation_on_random_pairs():
    rng = np.random.default_rng(0)
    for _ in range(300):
        qmz, qp = _random_clean_spectrum(rng, int(rng.integers(1, 60)))
        rmz, rp = _random_clean_spectrum(rng, int(rng.integers(1, 60)))
        # make about half of the shorter spectrum's peaks coincide within tolerance,
        # so the merge branch is exercised, then restore ascending m/z order
        k = min(len(qmz), len(rmz)) // 2
        rmz = rmz.copy()
        rmz[:k] = qmz[:k] + rng.uniform(-0.005, 0.005, k)
        order = np.argsort(rmz)
        rmz, rp = rmz[order], rp[order]
        expected = similarity.entropy_similarity(qmz, qp, rmz, rp, 0.01)
        assert abs(fastsim.entropy_similarity_nb(qmz, qp, rmz, rp, 0.01, 0.0) - expected) < 1e-9


def test_shift_equals_reference_on_shifted_peaks():
    rng = np.random.default_rng(1)
    for _ in range(100):
        qmz, qp = _random_clean_spectrum(rng, 30)
        shift = float(rng.uniform(-150, 150))
        rmz = qmz - shift  # a perfect analog once shifted back
        expected = similarity.entropy_similarity(qmz, qp, rmz + shift, qp, 0.01)
        assert abs(fastsim.entropy_similarity_nb(qmz, qp, rmz, qp, 0.01, shift) - expected) < 1e-9


def test_empty_spectrum_scores_zero():
    empty = np.empty(0)
    one = np.array([100.0])
    assert fastsim.entropy_similarity_nb(empty, empty, one, one, 0.01, 0.0) == 0.0
    assert fastsim.entropy_similarity_nb(one, one, empty, empty, 0.01, 0.0) == 0.0


def test_pack_spectra_round_trips_and_handles_empty_rows():
    store = fastsim.pack_spectra(
        [np.array([1.0, 2.0]), np.empty(0), np.array([3.0])],
        [np.array([0.5, 0.5]), np.empty(0), np.array([1.0])],
    )
    assert len(store) == 3
    assert store.offsets.tolist() == [0, 2, 2, 3]
    assert store.mz.tolist() == [1.0, 2.0, 3.0]
    assert len(fastsim.pack_spectra([], []).mz) == 0


def test_score_many_takes_max_of_plain_and_shifted_and_skips_empty():
    qmz = np.array([100.0, 150.0])
    qp = np.array([0.5, 0.5])
    store = fastsim.pack_spectra(
        [np.array([100.0, 150.0]), np.array([86.0, 136.0]), np.empty(0)],
        [np.array([0.5, 0.5]), np.array([0.5, 0.5]), np.empty(0)],
    )
    scores = fastsim.score_many(qmz, qp, store, np.array([0, 1, 2]), np.array([0.0, 14.0, 5.0]))
    assert np.isclose(scores[0], 1.0)
    assert np.isclose(scores[1], 1.0)  # identical once shifted by +14
    assert scores[2] == 0.0
    unshifted = fastsim.score_many(qmz, qp, store, np.array([1]))
    assert unshifted[0] < 0.1


def test_score_many_matches_single_calls():
    rng = np.random.default_rng(2)
    refs = [_random_clean_spectrum(rng, int(rng.integers(1, 40))) for _ in range(50)]
    store = fastsim.pack_spectra([r[0] for r in refs], [r[1] for r in refs])
    qmz, qp = _random_clean_spectrum(rng, 25)
    shifts = rng.uniform(-50, 50, 50)
    batch = fastsim.score_many(qmz, qp, store, np.arange(50), shifts)
    for k, (rmz, rp) in enumerate(refs):
        plain = similarity.entropy_similarity(qmz, qp, rmz, rp, 0.01)
        shifted = similarity.entropy_similarity(qmz, qp, rmz + shifts[k], rp, 0.01)
        assert abs(batch[k] - max(plain, shifted)) < 1e-9
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `$PY -m pytest tests/test_fastsim.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.fastsim'`.

- [ ] **Step 3: Implement `src/fastsim.py`**

```python
"""Entropy similarity compiled with numba, over flat peak arrays.

Same formula as `similarity.entropy_similarity` (Li et al. 2021; top-1
public solution's `entropy_sim` / `entropy_sim_shift`), rewritten so
Channel 2 can score one query spectrum against ~100k analog
representatives per call (Channel 2 spec, Section 3.3). The merged-spectrum
entropy is computed in one pass: with merged values m and T = sum(m),
S = -sum(m log m) / T + log T, which equals the reference implementation's
normalize-then-entropy. `tests/test_fastsim.py` pins equality with
`similarity.entropy_similarity` to 1e-9.
"""
import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

SHIFT_EPSILON = 0.001
"""Shifts smaller than this (Da) are treated as no shift (top-1's rule)."""


@dataclass
class PeakStore:
    """Many cleaned spectra in CSR form: spectrum i is
    `mz[offsets[i]:offsets[i + 1]]` / `probs[...]`."""

    offsets: np.ndarray
    mz: np.ndarray
    probs: np.ndarray

    def __len__(self) -> int:
        return len(self.offsets) - 1


def pack_spectra(mzs: list, probs: list) -> PeakStore:
    """Concatenate already-cleaned spectra (`similarity.clean_spectrum`
    output, m/z ascending) into a `PeakStore`. Empty spectra are kept as
    zero-length rows so indices stay aligned with the caller's rows."""
    lengths = np.fromiter((len(m) for m in mzs), dtype=np.int64, count=len(mzs))
    offsets = np.zeros(len(mzs) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    flat_mz = np.empty(offsets[-1], dtype=np.float64)
    flat_probs = np.empty(offsets[-1], dtype=np.float64)
    for i, (mz, p) in enumerate(zip(mzs, probs)):
        flat_mz[offsets[i] : offsets[i + 1]] = mz
        flat_probs[offsets[i] : offsets[i + 1]] = p
    return PeakStore(offsets=offsets, mz=flat_mz, probs=flat_probs)


@njit(cache=True)
def _entropy(p):
    s = 0.0
    for x in p:
        if x > 0.0:
            s -= x * math.log(x)
    return s


@njit(cache=True)
def _xlogx(x):
    if x > 0.0:
        return x * math.log(x)
    return 0.0


@njit(cache=True)
def entropy_similarity_nb(qmz, qp, rmz, rp, tolerance, shift):
    """`similarity.entropy_similarity(qmz, qp, rmz + shift, rp, tolerance)`."""
    nq = len(qmz)
    nr = len(rmz)
    if nq == 0 or nr == 0:
        return 0.0
    s_query = _entropy(qp)
    s_ref = _entropy(rp)
    total = 0.0
    sum_xlogx = 0.0
    i = 0
    j = 0
    while i < nq and j < nr:
        diff = qmz[i] - (rmz[j] + shift)
        if diff < -tolerance:
            value = qp[i]
            i += 1
        elif diff > tolerance:
            value = rp[j]
            j += 1
        else:
            value = qp[i] + rp[j]
            i += 1
            j += 1
        total += value
        sum_xlogx += _xlogx(value)
    while i < nq:
        total += qp[i]
        sum_xlogx += _xlogx(qp[i])
        i += 1
    while j < nr:
        total += rp[j]
        sum_xlogx += _xlogx(rp[j])
        j += 1
    if total <= 0.0:
        return 0.0
    s_merged = -sum_xlogx / total + math.log(total)
    return 1.0 - (2.0 * s_merged - s_query - s_ref) / math.log(4.0)


@njit(cache=True, parallel=True)
def _score_batch(qmz, qp, offsets, mz, probs, idx, shifts, tolerance):
    out = np.zeros(len(idx))
    for k in prange(len(idx)):
        c = idx[k]
        a = offsets[c]
        b = offsets[c + 1]
        if b <= a:
            continue
        score = entropy_similarity_nb(qmz, qp, mz[a:b], probs[a:b], tolerance, 0.0)
        shift = shifts[k]
        if shift >= SHIFT_EPSILON or shift <= -SHIFT_EPSILON:
            shifted = entropy_similarity_nb(qmz, qp, mz[a:b], probs[a:b], tolerance, shift)
            if shifted > score:
                score = shifted
        out[k] = score
    return out


def score_many(query_mz, query_probs, store: PeakStore, idx, shifts=None, tolerance: float = 0.01) -> np.ndarray:
    """Similarity of one cleaned query spectrum against `store` rows `idx`:
    max(plain, shifted) per row, where row k's reference peaks are moved by
    `shifts[k]` Da (the top-1 solution's mass-shifted analog match). Empty
    query or empty `idx` gives zeros."""
    idx = np.asarray(idx, dtype=np.int64)
    query_mz = np.asarray(query_mz, dtype=np.float64)
    if len(query_mz) == 0 or len(idx) == 0:
        return np.zeros(len(idx))
    shifts = np.zeros(len(idx)) if shifts is None else np.asarray(shifts, dtype=np.float64)
    return _score_batch(
        query_mz,
        np.asarray(query_probs, dtype=np.float64),
        store.offsets,
        store.mz,
        store.probs,
        idx,
        shifts,
        float(tolerance),
    )
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `$PY -m pytest tests/test_fastsim.py -v`
Expected: 6 passed (first run compiles; allow ~30 s).

- [ ] **Step 5: Speed probe (scratchpad script, synthetic data only)**

Write `<scratchpad>/speed_probe.py`:

```python
import time
import numpy as np
from src import fastsim, similarity

rng = np.random.default_rng(0)
n_refs = 100_000
# real cleaned spectra: median ~28 peaks at a 1% floor, long tail to 256 (EDA sections 3-4)
sizes = np.clip(rng.lognormal(np.log(28), 0.8, n_refs).astype(int), 1, 256)
refs = [similarity.clean_spectrum(np.sort(rng.uniform(50, 800, s)), rng.uniform(0.01, 1, s)) for s in sizes]
store = fastsim.pack_spectra([r[0] for r in refs], [r[1] for r in refs])
qmz, qp = similarity.clean_spectrum(np.sort(rng.uniform(50, 800, 30)), rng.uniform(0.01, 1, 30))
idx = np.arange(n_refs)
shifts = rng.uniform(-200, 200, n_refs)
fastsim.score_many(qmz, qp, store, idx[:10], shifts[:10])  # compile
t0 = time.perf_counter()
for _ in range(10):
    fastsim.score_many(qmz, qp, store, idx, shifts)
per_query = (time.perf_counter() - t0) / 10
print(f"{per_query:.3f} s per query spectrum vs {n_refs:,} refs "
      f"({per_query / n_refs * 1e6:.2f} us/comparison incl. shifted)")
print(f"projection 400 molecules x 3 spectra: {400 * 3 * per_query / 60:.1f} min")
print(f"projection tuning 1,500 molecules x 3 spectra x 5 draws: {1500 * 3 * 5 * per_query / 60:.1f} min")
```

Run: `$PY <scratchpad>/speed_probe.py` from the repo root (set `PYTHONPATH=.`).
Expected: prints both projections. **Decision rule (fixed now):** if the 400-molecule projection is > 60 min on this machine, stop and redesign (e.g. prefilter analogs by precursor-mass bins) before Task 2. If the tuning projection is > 90 min, reduce the tuning cohort in Task 7 to the size that fits 90 min and record that as a deviation. Record the printed numbers in the Task 1 commit message.

- [ ] **Step 6: Run the full suite and commit**

Run: `$PY -m pytest -q`
Expected: all pass (129 + 6).

```bash
git add src/fastsim.py tests/test_fastsim.py
git commit -m "Add numba entropy similarity for Channel 2 analog search

<paste the two speed-probe projection lines here>

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: candidate pool container (`src/pool.py`) + sources in RESOURCES.md

**Files:**
- Create: `src/pool.py`
- Modify: `RESOURCES.md` (`## Comparable projects` and `## Papers`)
- Test: `tests/test_pool.py`

**Interfaces:**
- Consumes: `config.DATA_PROCESSED_DIR`.
- Produces:
  - `POOL_DIR = config.DATA_PROCESSED_DIR / "pool"`, `FP_BYTES = 256`
  - `CandidatePool(inchikey14: np.ndarray[object], smiles: np.ndarray[object], neutral_mass: np.ndarray[float64] ascending, source: np.ndarray[object], fingerprints: np.ndarray[uint8, (n, 256)])` with attribute `row_of: dict[str, int]`.
  - `save_pool(frame: pd.DataFrame, fingerprints: np.ndarray, directory: Path) -> None` — `frame` has columns `inchikey14, smiles, neutral_mass, source` (+ optional extras), rows in the same order as `fingerprints`; sorts both by mass before writing `pool.parquet` + `fingerprints.npy`.
  - `load_pool(directory: Path = POOL_DIR) -> CandidatePool`
  - `window(pool, target_mass: float, ppm: float, exclude: frozenset = frozenset()) -> np.ndarray[int64]`
  - `tanimoto(a: np.ndarray[uint8 (n,256)], b: np.ndarray[uint8 (m,256)]) -> np.ndarray[float64 (n,m)]`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_pool.py
import numpy as np
import pandas as pd

from src import pool as pool_mod


def _fp(bits):
    dense = np.zeros(2048, dtype=np.uint8)
    dense[list(bits)] = 1
    return np.packbits(dense)


def _make_pool(tmp_path):
    frame = pd.DataFrame(
        {
            "inchikey14": ["C", "A", "B"],
            "smiles": ["CCC", "C", "CC"],
            "neutral_mass": [300.0, 100.0, 100.0005],
            "source": ["train", "coconut", "coconut"],
        }
    )
    fps = np.stack([_fp({5}), _fp({1, 2}), _fp({1, 3})])
    pool_mod.save_pool(frame, fps, tmp_path)
    return pool_mod.load_pool(tmp_path)


def test_save_and_load_sorts_by_mass_and_keeps_rows_aligned(tmp_path):
    pool = _make_pool(tmp_path)
    assert pool.inchikey14.tolist() == ["A", "B", "C"]
    assert pool.row_of == {"A": 0, "B": 1, "C": 2}
    assert np.array_equal(pool.fingerprints[2], _fp({5}))
    assert pool.source[2] == "train"


def test_window_is_ppm_based_and_honours_exclude(tmp_path):
    pool = _make_pool(tmp_path)
    assert pool_mod.window(pool, 100.0, 8.5).tolist() == [0, 1]
    assert pool_mod.window(pool, 100.0, 1.0).tolist() == [0]
    assert pool_mod.window(pool, 100.0, 8.5, exclude=frozenset({"A"})).tolist() == [1]
    assert len(pool_mod.window(pool, 200.0, 8.5)) == 0


def test_tanimoto_known_values_and_empty_inputs():
    a = np.stack([_fp({1, 2}), _fp({7})])
    b = np.stack([_fp({1, 3}), _fp({1, 2})])
    sim = pool_mod.tanimoto(a, b)
    assert np.allclose(sim, [[1 / 3, 1.0], [0.0, 0.0]])
    assert pool_mod.tanimoto(a, np.empty((0, 256), np.uint8)).shape == (2, 0)
    zero = np.zeros((1, 256), np.uint8)
    assert pool_mod.tanimoto(zero, zero)[0, 0] == 0.0
```

- [ ] **Step 2: Run to verify failure**

Run: `$PY -m pytest tests/test_pool.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.pool'`.

- [ ] **Step 3: Implement `src/pool.py`**

```python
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
```

- [ ] **Step 4: Run to verify pass**

Run: `$PY -m pytest tests/test_pool.py -v`
Expected: 3 passed.

- [ ] **Step 5: Record the sources in `RESOURCES.md`**

Under `## Comparable projects`, add:

```markdown
- **Top-1 public CASMI 2026 solution, "Mass-Shifted Analog Propagation"** (`discussion/SOLUTIONS/0-339-top-1-4-channel-transformer-analog-ensemble.ipynb`, cells CONFIG / Evidence Channels / rank_features)
  Why: source of Channel 2's candidate pool (COCONUT + train), ±8.5 ppm window, ±200 Da analog window, 100 analogs, `Tanimoto × sim^4` propagation and max(plain, shifted) entropy match — reproduced in `src/pool.py`, `src/analogs.py`, `src/channel2.py`, every value re-validated on our tuning cohort.
```

Under `## Papers`, add:

```markdown
- **Watrous et al. 2012, "Mass spectral molecular networking of living microbial colonies", PNAS 109(26):E1743-52** (https://doi.org/10.1073/pnas.1203689109)
  Why: the molecular-networking premise behind Channel 2 — structurally related molecules give similar (often mass-shifted) MS/MS spectra, so a spectral neighbour's structure is evidence about an unknown's structure.
```

Before writing the Watrous entry, confirm the DOI resolves with the `paper-lookup` skill (Crossref); if any bibliographic field differs, use Crossref's values.

- [ ] **Step 6: Full suite and commit**

Run: `$PY -m pytest -q` — Expected: all pass.

```bash
git add src/pool.py tests/test_pool.py RESOURCES.md
git commit -m "Add the Channel 2 candidate pool container and record its sources

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: offline pool build (`src/poolbuild.py` + `scripts/build_pool.py`)

RDKit logic lives in `src/poolbuild.py` (importable and unit-testable); `scripts/build_pool.py` is the thin CLI. This is a small refinement of the spec's file table (which named only the script) so the RDKit code can be tested; `src/pool.py` stays RDKit-free.

**Files:**
- Create: `src/poolbuild.py`, `scripts/build_pool.py`
- Test: `tests/test_poolbuild.py`

**Interfaces:**
- Consumes: `evaluate.canonicalize_to_inchikey14(smiles) -> str | None`; `pool.save_pool`, `pool.POOL_DIR`; `data.load_metadata`.
- Produces:
  - `describe_structure(smiles: str) -> dict | None` with keys `inchikey14, smiles, neutral_mass, charged, multi_fragment, fingerprint` (uint8[256]); `None` if unparsable.
  - `assemble_pool(coconut: list[dict | None], train: list[tuple[str, dict | None]]) -> tuple[pd.DataFrame, np.ndarray, dict]` — `train` pairs are (train's own `inchikey14`, description). Returns frame (`inchikey14, smiles, neutral_mass, source, charged, multi_fragment`), fingerprints, and a report dict.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_poolbuild.py
import numpy as np

from src import poolbuild


def test_describe_structure_basic_fields():
    d = poolbuild.describe_structure("CCO")
    assert d["inchikey14"] == "LFQSCWFLJHTTHZ"
    assert abs(d["neutral_mass"] - 46.0418648) < 1e-5
    assert d["fingerprint"].dtype == np.uint8 and d["fingerprint"].shape == (256,)
    assert not d["charged"] and not d["multi_fragment"]


def test_describe_structure_keeps_largest_fragment_and_flags_charge():
    salt = poolbuild.describe_structure("CC(=O)[O-].[Na+]")
    assert salt["multi_fragment"]
    assert salt["charged"]  # acetate anion is the largest fragment
    assert salt["smiles"] == "CC(=O)[O-]"


def test_describe_structure_unparsable_returns_none():
    assert poolbuild.describe_structure("not-a-smiles") is None
    assert poolbuild.describe_structure("") is None


def test_assemble_pool_dedupes_prefers_coconut_and_reports():
    ethanol = poolbuild.describe_structure("CCO")
    methanol = poolbuild.describe_structure("CO")
    propanol = poolbuild.describe_structure("CCCO")
    frame, fps, report = poolbuild.assemble_pool(
        coconut=[ethanol, ethanol, None, methanol],
        train=[("LFQSCWFLJHTTHZ", ethanol), ("BDERNNFJNOPAEC", propanol), ("BAD", None)],
    )
    assert sorted(frame["inchikey14"]) == sorted(["LFQSCWFLJHTTHZ", "OKKJLVBELUTLKV", "BDERNNFJNOPAEC"])
    assert frame.set_index("inchikey14").loc["LFQSCWFLJHTTHZ", "source"] == "coconut"
    assert frame.set_index("inchikey14").loc["BDERNNFJNOPAEC", "source"] == "train"
    assert len(fps) == len(frame)
    assert report["coconut_unparsable"] == 1
    assert report["coconut_duplicates"] == 1
    assert report["train_unparsable"] == 1
    assert report["train_key_mismatch"] == 0
```

- [ ] **Step 2: Run to verify failure**

Run: `$PY -m pytest tests/test_poolbuild.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.poolbuild'`.

- [ ] **Step 3: Implement `src/poolbuild.py`**

```python
"""Offline (RDKit) construction of the Channel 2 candidate pool
(Channel 2 spec, Section 3.1). Not imported by the Kaggle notebook.

Per structure: keep the largest fragment (salts/mixtures), tautomer-
canonical InChIKey14 via `evaluate.canonicalize_to_inchikey14` (the
metric's own key, RDKit 2026.03.3), neutral monoisotopic mass of that
fragment, Morgan radius-2 2048-bit fingerprint packed to 256 bytes.
Charged and multi-fragment entries are flagged and counted, not dropped.
"""
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

from src import evaluate

RDLogger.DisableLog("rdApp.*")
FP_BITS = 2048
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)


def describe_structure(smiles: str) -> dict | None:
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fragments = Chem.GetMolFrags(mol, asMols=True)
    multi_fragment = len(fragments) > 1
    if multi_fragment:
        mol = max(fragments, key=lambda fragment: fragment.GetNumHeavyAtoms())
    main_smiles = Chem.MolToSmiles(mol)
    key = evaluate.canonicalize_to_inchikey14(main_smiles)
    if key is None:
        return None
    return {
        "inchikey14": key,
        "smiles": main_smiles,
        "neutral_mass": float(rdMolDescriptors.CalcExactMolWt(mol)),
        "charged": Chem.GetFormalCharge(mol) != 0,
        "multi_fragment": multi_fragment,
        "fingerprint": np.packbits(_MORGAN.GetFingerprintAsNumPy(mol).astype(np.uint8)),
    }


def assemble_pool(coconut: list, train: list) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """COCONUT rows first (deduplicated by key, source "coconut"), then
    train structures whose own `inchikey14` is not already present (source
    "train"). Train rows keep train's own key so the harness can match
    held-out truths by key; `train_key_mismatch` counts rows where it
    differs from the recomputed key (expected 0 -- investigate if not)."""
    report = {"coconut_unparsable": 0, "coconut_duplicates": 0, "train_unparsable": 0, "train_key_mismatch": 0}
    rows, fingerprints, seen = [], [], set()

    def add(key, description, source):
        rows.append(
            {
                "inchikey14": key,
                "smiles": description["smiles"],
                "neutral_mass": description["neutral_mass"],
                "source": source,
                "charged": description["charged"],
                "multi_fragment": description["multi_fragment"],
            }
        )
        fingerprints.append(description["fingerprint"])
        seen.add(key)

    for description in coconut:
        if description is None:
            report["coconut_unparsable"] += 1
        elif description["inchikey14"] in seen:
            report["coconut_duplicates"] += 1
        else:
            add(description["inchikey14"], description, "coconut")

    for key, description in train:
        if description is None:
            report["train_unparsable"] += 1
            continue
        if description["inchikey14"] != key:
            report["train_key_mismatch"] += 1
        if key not in seen:
            add(key, description, "train")

    frame = pd.DataFrame(rows, columns=["inchikey14", "smiles", "neutral_mass", "source", "charged", "multi_fragment"])
    report["pool_size"] = len(frame)
    report["from_coconut"] = int((frame["source"] == "coconut").sum())
    report["from_train"] = int((frame["source"] == "train").sum())
    report["charged"] = int(frame["charged"].sum())
    report["multi_fragment"] = int(frame["multi_fragment"].sum())
    fps = np.stack(fingerprints) if fingerprints else np.empty((0, FP_BITS // 8), np.uint8)
    return frame, fps, report
```

- [ ] **Step 4: Run to verify pass**

Run: `$PY -m pytest tests/test_poolbuild.py -v`
Expected: 4 passed. (If `test_describe_structure_basic_fields`'s mass tolerance fails by a tiny amount, print the value and fix the expected constant — ethanol's monoisotopic mass is 46.041865.)

- [ ] **Step 5: Write `scripts/build_pool.py`**

```python
"""Build the Channel 2 candidate pool (run once, offline, by the user).

Usage (repo root):  C:\\Users\\alher\\anaconda3\\envs\\casmi2026\\python.exe scripts/build_pool.py [--limit N]

Reads COCONUT (`data/raw/coconut/coconut_csv_lite-09-2026.csv`, column
`canonical_smiles`) and train's metadata only (no spectra). Writes
`data/processed/pool/{pool.parquet,fingerprints.npy,build_report.json}`.
`--limit N` builds from the first N COCONUT rows and N train structures, to
time the run before the full build.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src import config, data, pool, poolbuild  # noqa: E402

COCONUT_CSV = config.DATA_RAW_DIR / "coconut" / "coconut_csv_lite-09-2026.csv"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, default=pool.POOL_DIR)
    args = parser.parse_args()

    coconut_smiles = pd.read_csv(COCONUT_CSV, usecols=["canonical_smiles"])["canonical_smiles"].tolist()
    train = (
        data.load_metadata(config.TRAIN_PARQUET, columns=["inchikey14", "normalized_smiles"])
        .dropna()
        .drop_duplicates("inchikey14")
    )
    if args.limit:
        coconut_smiles = coconut_smiles[: args.limit]
        train = train.head(args.limit)
    print(f"COCONUT rows: {len(coconut_smiles):,}; train structures: {len(train):,}", flush=True)

    start = time.time()
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as workers:
        coconut = workers.map(poolbuild.describe_structure, coconut_smiles, chunksize=500)
        print(f"COCONUT described in {time.time() - start:.0f}s", flush=True)
        train_desc = workers.map(poolbuild.describe_structure, train["normalized_smiles"].tolist(), chunksize=500)
        print(f"train described in {time.time() - start:.0f}s", flush=True)

    frame, fingerprints, report = poolbuild.assemble_pool(coconut, list(zip(train["inchikey14"], train_desc)))
    pool.save_pool(frame, fingerprints, args.out)
    report["seconds"] = round(time.time() - start)
    (args.out / "build_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Commit code, then time a limited build (user runs)**

Run: `$PY -m pytest -q` — Expected: all pass.

```bash
git add src/poolbuild.py scripts/build_pool.py tests/test_poolbuild.py
git commit -m "Add the offline Channel 2 pool build (RDKit)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

Ask the user to run (their Jupyter kernel idle): `$PY scripts/build_pool.py --limit 5000 --out <scratchpad>/pool_probe` and paste the output. Project the full time as `seconds × (480,000 + 250,000) / 10,000`. If > 3 h, tell the user and agree on running it overnight.

- [ ] **Step 7: Full build (user runs) and review the report**

User runs `$PY scripts/build_pool.py`. Check the pasted report: `pool_size` ≈ 700-760k; `train_key_mismatch` — if > 0.5% of train structures, stop and investigate before Task 4 (the harness matches truths by key); `charged` / `multi_fragment` / unparsable counts written into the README Progress log. `data/processed/` is not committed (check `.gitignore`); commit only a README Progress bullet with the report numbers.

---

### Task 4: analog index and search (`src/analogs.py`)

**Files:**
- Create: `src/analogs.py`
- Test: `tests/test_analogs.py`

**Interfaces:**
- Consumes: `features.neutral_mass`; `similarity.clean_spectrum(mz, intensities, precursor_mz=..., intensity_floor=..., max_peaks=..., intensity_power=..., entropy_weight=...)` (keyword arguments only — positional calls shift arguments silently); `fastsim.pack_spectra`, `fastsim.score_many`; `pool.CandidatePool`.
- Produces:
  - `representative_rows(meta: pd.DataFrame) -> pd.Index` — one row label per `inchikey14`: the valid-adduct row with the most `num_peaks` (first on ties).
  - `AnalogIndex(inchikey14: np.ndarray[object], neutral_mass: np.ndarray ascending, store: fastsim.PeakStore, fingerprints: np.ndarray[uint8 (n,256)])`
  - `build_analog_index(rep_df: pd.DataFrame, pool: CandidatePool) -> AnalogIndex` — `rep_df` columns: `inchikey14, precursor_mz, adduct, ms2_mzs, ms2_normalized_intensities`. Drops rows with invalid adduct or key not in the pool.
  - `molecule_analogs(index, spectra: list[tuple[np.ndarray, np.ndarray]], target_mass: float, window_da: float = 200.0, n_analog: int = 100, tolerance: float = 0.01) -> tuple[np.ndarray[int64], np.ndarray[float64]]` — rows of `index` sorted by descending similarity (max over the molecule's cleaned spectra), zero-similarity rows dropped.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_analogs.py
import numpy as np
import pandas as pd

from src import analogs, config, similarity
from src import pool as pool_mod

PROTON = config.ADDUCTS["[M+H]+"][2]


def _fp(bit):
    dense = np.zeros(2048, dtype=np.uint8)
    dense[bit] = 1
    return np.packbits(dense)


def _pool(tmp_path, keys, masses):
    frame = pd.DataFrame({"inchikey14": keys, "smiles": keys, "neutral_mass": masses, "source": ["coconut"] * len(keys)})
    pool_mod.save_pool(frame, np.stack([_fp(i) for i in range(len(keys))]), tmp_path)
    return pool_mod.load_pool(tmp_path)


def test_representative_rows_picks_richest_valid_row_per_structure():
    meta = pd.DataFrame(
        {
            "inchikey14": ["A", "A", "A", "B"],
            "adduct": ["[M+H]+", "[M+H]+", "[2M+H]+", "[M-H]-"],
            "precursor_mz": [101.0, 101.0, 201.0, 99.0],
            "num_peaks": [5, 9, 50, 3],
        }
    )
    assert analogs.representative_rows(meta).tolist() == [1, 3]


def test_build_analog_index_sorts_by_mass_and_drops_keys_missing_from_pool(tmp_path):
    pool = _pool(tmp_path, ["A", "B"], [100.0, 150.0])
    rep_df = pd.DataFrame(
        {
            "inchikey14": ["B", "A", "Z"],
            "precursor_mz": [150.0 + PROTON, 100.0 + PROTON, 120.0 + PROTON],
            "adduct": ["[M+H]+"] * 3,
            "ms2_mzs": [np.array([60.0, 80.0])] * 3,
            "ms2_normalized_intensities": [np.array([1.0, 0.5])] * 3,
        }
    )
    index = analogs.build_analog_index(rep_df, pool)
    assert index.inchikey14.tolist() == ["A", "B"]
    assert np.allclose(index.neutral_mass, [100.0, 150.0])
    assert np.array_equal(index.fingerprints[1], pool.fingerprints[pool.row_of["B"]])


def test_molecule_analogs_finds_shifted_analog_and_respects_window(tmp_path):
    pool = _pool(tmp_path, ["A", "B", "C"], [100.0, 114.0, 400.0])
    rep_df = pd.DataFrame(
        {
            "inchikey14": ["A", "B", "C"],
            "precursor_mz": [100.0 + PROTON, 114.0 + PROTON, 400.0 + PROTON],
            "adduct": ["[M+H]+"] * 3,
            "ms2_mzs": [np.array([50.0, 70.0]), np.array([64.0, 84.0]), np.array([50.0, 70.0])],
            "ms2_normalized_intensities": [np.array([1.0, 0.5])] * 3,
        }
    )
    index = analogs.build_analog_index(rep_df, pool)
    # the query must be cleaned exactly like the references (entropy weighting changes probs)
    query = [similarity.clean_spectrum(np.array([64.0, 84.0]), np.array([1.0, 0.5]))]
    rows, sims = analogs.molecule_analogs(index, query, target_mass=114.0, window_da=200.0, n_analog=10)
    keys = index.inchikey14[rows].tolist()
    assert keys[0] in {"A", "B"} and set(keys[:2]) == {"A", "B"}  # B exact, A after +14 shift
    assert np.allclose(sims[:2], 1.0)
    assert "C" not in keys  # 286 Da away, outside the window


def test_molecule_analogs_empty_inputs(tmp_path):
    pool = _pool(tmp_path, ["A"], [100.0])
    rep_df = pd.DataFrame(
        {
            "inchikey14": ["A"],
            "precursor_mz": [100.0 + PROTON],
            "adduct": ["[M+H]+"],
            "ms2_mzs": [np.array([50.0])],
            "ms2_normalized_intensities": [np.array([1.0])],
        }
    )
    index = analogs.build_analog_index(rep_df, pool)
    rows, sims = analogs.molecule_analogs(index, [], target_mass=100.0)
    assert len(rows) == 0 and len(sims) == 0
    rows, sims = analogs.molecule_analogs(index, [(np.array([50.0]), np.array([1.0]))], target_mass=900.0)
    assert len(rows) == 0
```

- [ ] **Step 2: Run to verify failure**

Run: `$PY -m pytest tests/test_analogs.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.analogs'`.

- [ ] **Step 3: Implement `src/analogs.py`**

```python
"""Analog search for Channel 2 (spec Section 1, step 3): one
representative spectrum per train structure, searched within ±window_da
of the query's neutral mass with max(plain, mass-shifted) entropy
similarity. Reproduces the top-1 public solution's `build_rep` +
`analog_sim` (RESOURCES.md, "Comparable projects").
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import fastsim, features, similarity
from src.pool import CandidatePool


@dataclass
class AnalogIndex:
    inchikey14: np.ndarray
    neutral_mass: np.ndarray
    store: fastsim.PeakStore
    fingerprints: np.ndarray


def representative_rows(meta: pd.DataFrame) -> pd.Index:
    """Per `inchikey14`, the row (label) with the most raw peaks among rows
    whose adduct is in `config.ADDUCTS` -- top-1's "richest spectrum"."""
    mass = features.neutral_mass(meta["precursor_mz"].to_numpy(), meta["adduct"].to_numpy())
    valid = meta.loc[~np.isnan(mass), ["inchikey14", "num_peaks"]]
    if valid.empty:
        return pd.Index([], dtype=np.int64)
    best = valid.groupby("inchikey14", sort=False)["num_peaks"].idxmax()
    return pd.Index(np.sort(best.to_numpy()))


def build_analog_index(
    rep_df: pd.DataFrame,
    pool: CandidatePool,
    intensity_floor: float = 0.002,
    max_peaks: int = 256,
    intensity_power: float = 1.0,
) -> AnalogIndex:
    """Clean each representative (precursor+2 Da strip included) and pack
    them in neutral-mass order. Structures missing from the pool are dropped
    -- they have no fingerprint to propagate to candidates."""
    mass = features.neutral_mass(rep_df["precursor_mz"].to_numpy(), rep_df["adduct"].to_numpy())
    in_pool = np.fromiter((key in pool.row_of for key in rep_df["inchikey14"]), dtype=bool, count=len(rep_df))
    keep = ~np.isnan(mass) & in_pool
    rows = rep_df.loc[keep]
    mass = mass[keep]
    order = np.argsort(mass, kind="stable")

    keys = rows["inchikey14"].to_numpy(dtype=object)[order]
    mzs, probs = [], []
    for mz, intensity, precursor in zip(
        rows["ms2_mzs"].to_numpy()[order],
        rows["ms2_normalized_intensities"].to_numpy()[order],
        rows["precursor_mz"].to_numpy()[order],
    ):
        clean_mz, clean_probs = similarity.clean_spectrum(
            mz,
            intensity,
            precursor_mz=precursor,
            intensity_floor=intensity_floor,
            max_peaks=max_peaks,
            intensity_power=intensity_power,
            entropy_weight=True,
        )
        mzs.append(clean_mz)
        probs.append(clean_probs)

    fingerprints = pool.fingerprints[[pool.row_of[key] for key in keys]] if len(keys) else np.empty((0, 256), np.uint8)
    return AnalogIndex(
        inchikey14=keys,
        neutral_mass=mass[order],
        store=fastsim.pack_spectra(mzs, probs),
        fingerprints=fingerprints,
    )


def molecule_analogs(
    index: AnalogIndex,
    spectra: list,
    target_mass: float,
    window_da: float = 200.0,
    n_analog: int = 100,
    tolerance: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Top `n_analog` representatives within ±`window_da` of `target_mass`,
    by max similarity over the molecule's cleaned `spectra`; each reference
    is also tried shifted by `target_mass - its mass`."""
    empty = (np.empty(0, dtype=np.int64), np.empty(0))
    if not spectra or np.isnan(target_mass):
        return empty
    lo = np.searchsorted(index.neutral_mass, target_mass - window_da, side="left")
    hi = np.searchsorted(index.neutral_mass, target_mass + window_da, side="right")
    idx = np.arange(lo, hi, dtype=np.int64)
    if len(idx) == 0:
        return empty
    shifts = target_mass - index.neutral_mass[idx]
    best = np.zeros(len(idx))
    for mz, probs in spectra:
        if len(mz):
            best = np.maximum(best, fastsim.score_many(mz, probs, index.store, idx, shifts, tolerance))
    top = np.argsort(-best, kind="stable")[:n_analog]
    top = top[best[top] > 0]
    return idx[top], best[top]
```

- [ ] **Step 4: Run to verify pass**

Run: `$PY -m pytest tests/test_analogs.py -v` — Expected: 4 passed.

- [ ] **Step 5: Full suite and commit**

Run: `$PY -m pytest -q` — Expected: all pass.

```bash
git add src/analogs.py tests/test_analogs.py
git commit -m "Add Channel 2 analog index and mass-shifted analog search

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: scoring and ranking (`src/channel2.py`)

**Files:**
- Create: `src/channel2.py`
- Test: `tests/test_channel2.py`

**Interfaces:**
- Consumes: `pool.window`, `pool.tanimoto`, `pool.CandidatePool`; `analogs.AnalogIndex`, `analogs.molecule_analogs`; `features.neutral_mass`; `similarity.clean_spectrum`; Channel 1 output shape `dict[molecule_id, list[tuple[inchikey14, float]]]` from `channel1.predict_channel1`.
- Produces:
  - `Channel2Params(ppm_window=8.5, analog_window_da=200.0, n_analog=100, sim_power=4.0, w=1.0, tolerance=0.01)` (frozen dataclass).
  - `MoleculeEvidence(target_mass: float, candidates: np.ndarray[int64] (pool rows), analog_rows: np.ndarray[int64], analog_sims: np.ndarray)`
  - `gather_evidence(molecule_rows: pd.DataFrame, pool, index, params) -> MoleculeEvidence` — `molecule_rows` has `precursor_mz, adduct, ms2_mzs, ms2_normalized_intensities`.
  - `analog_scores(candidate_fps, analog_fps, analog_sims, sim_power) -> np.ndarray`
  - `rank_evidence(evidence, pool, index, lib_hits: dict[str, float], params, exclude: frozenset = frozenset()) -> list[str]` — all non-excluded candidates, best first.
  - `mass_only_ranking(evidence, pool, exclude: frozenset = frozenset()) -> list[str]`
  - `predict_channel2(query_df, pool, index, lib_predictions, params, exclude=frozenset()) -> dict[str, list[str]]` — keyed by `query_df["molecule_id"]`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_channel2.py
import numpy as np
import pandas as pd

from src import analogs, channel2, config, pool as pool_mod

PROTON = config.ADDUCTS["[M+H]+"][2]


def _fp(bits):
    dense = np.zeros(2048, dtype=np.uint8)
    dense[list(bits)] = 1
    return np.packbits(dense)


def _setup(tmp_path):
    # candidates X and Y share mass 200; analog R (mass 186, -CH2) looks like X
    frame = pd.DataFrame(
        {
            "inchikey14": ["R", "X", "Y"],
            "smiles": ["R", "X", "Y"],
            "neutral_mass": [186.0, 200.0, 200.0005],
            "source": ["train", "coconut", "coconut"],
        }
    )
    fps = np.stack([_fp({1, 2, 3}), _fp({1, 2, 3, 4}), _fp({9})])
    pool_mod.save_pool(frame, fps, tmp_path)
    pool = pool_mod.load_pool(tmp_path)
    rep_df = pd.DataFrame(
        {
            "inchikey14": ["R"],
            "precursor_mz": [186.0 + PROTON],
            "adduct": ["[M+H]+"],
            "ms2_mzs": [np.array([60.0, 90.0])],
            "ms2_normalized_intensities": [np.array([1.0, 0.5])],
        }
    )
    index = analogs.build_analog_index(rep_df, pool)
    query = pd.DataFrame(
        {
            "molecule_id": ["m1"],
            "precursor_mz": [200.0 + PROTON],
            "adduct": ["[M+H]+"],
            "ms2_mzs": [np.array([74.0, 104.0])],  # R's peaks shifted +14
            "ms2_normalized_intensities": [np.array([1.0, 0.5])],
        }
    )
    return pool, index, query


def test_analog_evidence_ranks_the_analog_like_candidate_first(tmp_path):
    pool, index, query = _setup(tmp_path)
    ranked = channel2.predict_channel2(query, pool, index, {}, channel2.Channel2Params())
    assert ranked["m1"][:2] == ["X", "Y"]


def test_library_hit_can_outrank_analog_evidence(tmp_path):
    pool, index, query = _setup(tmp_path)
    ranked = channel2.predict_channel2(query, pool, index, {"m1": [("Y", 0.99)]}, channel2.Channel2Params(w=0.5))
    assert ranked["m1"][0] == "Y"


def test_exclude_removes_candidates(tmp_path):
    pool, index, query = _setup(tmp_path)
    ranked = channel2.predict_channel2(query, pool, index, {}, channel2.Channel2Params(), exclude=frozenset({"X"}))
    assert "X" not in ranked["m1"]


def test_no_analogs_falls_back_to_mass_error(tmp_path):
    pool, index, query = _setup(tmp_path)
    params = channel2.Channel2Params(analog_window_da=1.0)  # R is 14 Da away: no analogs
    ranked = channel2.predict_channel2(query, pool, index, {}, params)
    assert ranked["m1"] == ["X", "Y"]  # X has the smaller mass error


def test_molecule_without_usable_spectrum_gets_empty_list(tmp_path):
    pool, index, query = _setup(tmp_path)
    query.loc[0, "adduct"] = "[M+2H]2+"  # not in config.ADDUCTS
    ranked = channel2.predict_channel2(query, pool, index, {}, channel2.Channel2Params())
    assert ranked["m1"] == []


def test_analog_scores_power_and_empty():
    cand = np.stack([_fp({1, 2}), _fp({7})])
    ana = np.stack([_fp({1, 2})])
    scores = channel2.analog_scores(cand, ana, np.array([0.5]), sim_power=2.0)
    assert np.allclose(scores, [0.25, 0.0])
    assert np.allclose(channel2.analog_scores(cand, np.empty((0, 256), np.uint8), np.empty(0), 4.0), [0.0, 0.0])
```

- [ ] **Step 2: Run to verify failure**

Run: `$PY -m pytest tests/test_channel2.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.channel2'`.

- [ ] **Step 3: Implement `src/channel2.py`**

```python
"""Channel 2: candidate retrieval from the pool + analog propagation
(Channel 2 spec, Section 1). score = lib + w * max_a Tanimoto(c, a) *
sim(query, a) ** sim_power, ties broken by smaller mass error. Source: the
top-1 public solution's analog channel (RESOURCES.md); every parameter is
re-validated on the tuning cohort (notebooks/03_channel2_analogs.ipynb).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import analogs, features, similarity
from src import pool as pool_mod
from src.analogs import AnalogIndex
from src.pool import CandidatePool


@dataclass(frozen=True)
class Channel2Params:
    ppm_window: float = 8.5
    analog_window_da: float = 200.0
    n_analog: int = 100
    sim_power: float = 4.0
    w: float = 1.0
    tolerance: float = 0.01


@dataclass
class MoleculeEvidence:
    target_mass: float
    candidates: np.ndarray
    analog_rows: np.ndarray
    analog_sims: np.ndarray


def _clean_spectra(molecule_rows: pd.DataFrame) -> list:
    spectra = []
    for mz, intensity, precursor in zip(
        molecule_rows["ms2_mzs"], molecule_rows["ms2_normalized_intensities"], molecule_rows["precursor_mz"]
    ):
        clean_mz, clean_probs = similarity.clean_spectrum(mz, intensity, precursor_mz=precursor, entropy_weight=True)
        if len(clean_mz):
            spectra.append((clean_mz, clean_probs))
    return spectra


def gather_evidence(
    molecule_rows: pd.DataFrame, pool: CandidatePool, index: AnalogIndex, params: Channel2Params
) -> MoleculeEvidence:
    """Everything the ranking needs for one molecule, computed once so the
    tuning grid can re-score it cheaply (`rank_evidence`)."""
    masses = features.neutral_mass(molecule_rows["precursor_mz"].to_numpy(), molecule_rows["adduct"].to_numpy())
    valid = ~np.isnan(masses)
    empty = np.empty(0, dtype=np.int64)
    if not valid.any():
        return MoleculeEvidence(np.nan, empty, empty, np.empty(0))
    target = float(np.median(masses[valid]))
    rows, sims = analogs.molecule_analogs(
        index,
        _clean_spectra(molecule_rows.loc[valid]),
        target,
        window_da=params.analog_window_da,
        n_analog=params.n_analog,
        tolerance=params.tolerance,
    )
    return MoleculeEvidence(target, pool_mod.window(pool, target, params.ppm_window), rows, sims)


def analog_scores(candidate_fps, analog_fps, analog_sims, sim_power: float) -> np.ndarray:
    if len(candidate_fps) == 0 or len(analog_sims) == 0:
        return np.zeros(len(candidate_fps))
    weights = np.clip(np.asarray(analog_sims, dtype=np.float64), 0.0, None) ** sim_power
    return (pool_mod.tanimoto(candidate_fps, analog_fps) * weights[None, :]).max(axis=1)


def _restrict_analogs(evidence: MoleculeEvidence, index: AnalogIndex, params: Channel2Params):
    """Evidence is gathered with the widest window / most analogs; a
    narrower configuration keeps the ones inside its window, best first."""
    rows, sims = evidence.analog_rows, evidence.analog_sims
    inside = np.abs(index.neutral_mass[rows] - evidence.target_mass) <= params.analog_window_da
    return rows[inside][: params.n_analog], sims[inside][: params.n_analog]


def _candidates(evidence: MoleculeEvidence, pool: CandidatePool, exclude: frozenset) -> np.ndarray:
    cand = evidence.candidates
    if exclude and len(cand):
        keep = np.fromiter((key not in exclude for key in pool.inchikey14[cand]), dtype=bool, count=len(cand))
        cand = cand[keep]
    return cand


def rank_evidence(
    evidence: MoleculeEvidence,
    pool: CandidatePool,
    index: AnalogIndex,
    lib_hits: dict,
    params: Channel2Params,
    exclude: frozenset = frozenset(),
) -> list[str]:
    cand = _candidates(evidence, pool, exclude)
    if len(cand) == 0:
        return []
    keys = pool.inchikey14[cand]
    rows, sims = _restrict_analogs(evidence, index, params)
    analog = analog_scores(pool.fingerprints[cand], index.fingerprints[rows], sims, params.sim_power)
    lib = np.array([lib_hits.get(key, 0.0) for key in keys])
    score = lib + params.w * analog
    mass_error = np.abs(pool.neutral_mass[cand] - evidence.target_mass)
    return keys[np.lexsort((mass_error, -score))].tolist()


def mass_only_ranking(evidence: MoleculeEvidence, pool: CandidatePool, exclude: frozenset = frozenset()) -> list[str]:
    cand = _candidates(evidence, pool, exclude)
    mass_error = np.abs(pool.neutral_mass[cand] - evidence.target_mass)
    return pool.inchikey14[cand[np.argsort(mass_error, kind="stable")]].tolist()


def predict_channel2(
    query_df: pd.DataFrame,
    pool: CandidatePool,
    index: AnalogIndex,
    lib_predictions: dict,
    params: Channel2Params,
    exclude: frozenset = frozenset(),
) -> dict[str, list[str]]:
    ranked = {}
    for molecule_id, molecule_rows in query_df.groupby("molecule_id", sort=False):
        evidence = gather_evidence(molecule_rows, pool, index, params)
        lib_hits = dict(lib_predictions.get(molecule_id, []))
        ranked[molecule_id] = rank_evidence(evidence, pool, index, lib_hits, params, exclude)
    return ranked
```

- [ ] **Step 4: Run to verify pass**

Run: `$PY -m pytest tests/test_channel2.py -v` — Expected: 6 passed.

- [ ] **Step 5: Full suite and commit**

Run: `$PY -m pytest -q` — Expected: all pass.

```bash
git add src/channel2.py tests/test_channel2.py
git commit -m "Add Channel 2 scoring: library + analog propagation, mass-error tie-break

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Class-2 harness plumbing (`src/class2eval.py`)

**Files:**
- Create: `src/class2eval.py`
- Test: `tests/test_class2eval.py`

**Interfaces:**
- Consumes: `channel2.*`; `submission.pad_with_nearest_mass`, `submission.structure_mass_table`; `evaluate.paired_bootstrap_ci`; `features.neutral_mass`; `config.RANDOM_STATE`, `config.TOPN`.
- Produces:
  - `TUNING_LIBS = ("riken", "massbank", "mona", "msdial", "gnps")`, `REPORT_LIB = "enveda-np-examples"`, `NOISE_FLOOR = 0.0118`
  - `tuning_cohort(meta, n=1500, seed=config.RANDOM_STATE) -> list[str]`
  - `report_cohort(meta) -> list[str]`
  - `sample_query_rows(meta, candidate_rows: pd.Index, counts: np.ndarray, seed: int) -> pd.Index`
  - `pool_exclusions(held_out: set[str], pool) -> frozenset`
  - `check_no_leaks(lib_predictions: dict, index: AnalogIndex, held_out: set[str]) -> dict` with keys `lib_leaks`, `analog_leaks` (lists; both must be empty).
  - `reciprocal_rank_by_key(ranked: list[str], truth: str, k: int = 25) -> float`
  - `score_arms(evidence: dict[str, MoleculeEvidence], lib_predictions: dict, pool, index, params, padding_table: pd.DataFrame, exclude: frozenset) -> pd.DataFrame` with columns `molecule, arm, rr`; arms `channel1`, `mass_only`, `channel2`; molecule id = truth `inchikey14`.
  - `gate(per_molecule: pd.DataFrame, candidate: str = "channel2", baseline: str = "channel1", noise_floor: float = NOISE_FLOOR, seed: int = config.RANDOM_STATE) -> dict` with `mean, ci_low, ci_high, n, passed`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_class2eval.py
import time

import numpy as np
import pandas as pd

from src import analogs, channel2, class2eval, config, fastsim
from src import pool as pool_mod

PROTON = config.ADDUCTS["[M+H]+"][2]


def _meta():
    return pd.DataFrame(
        {
            "ingest_lib": ["riken", "riken", "gnps", "enveda-np-examples", "mona", "enveda-180"],
            "inchikey14": ["A", "A", "B", "B", "C", "D"],
            "adduct": ["[M+H]+"] * 6,
            "precursor_mz": [100.0 + PROTON] * 6,
            "num_peaks": [3] * 6,
        }
    )


def test_cohorts_keep_report_structures_out_of_tuning():
    meta = _meta()
    assert class2eval.report_cohort(meta) == ["B"]
    assert class2eval.tuning_cohort(meta, n=10) == ["A", "C"]  # B excluded, D not an NP library


def test_sample_query_rows_respects_counts_and_availability():
    meta = pd.DataFrame(
        {
            "inchikey14": ["A"] * 5 + ["B"],
            "adduct": ["[M+H]+"] * 5 + ["[M+2H]2+"],
            "precursor_mz": [101.0] * 6,
        }
    )
    rows = class2eval.sample_query_rows(meta, meta.index, np.array([3]), seed=0)
    assert len(rows) == 3 and set(meta.loc[rows, "inchikey14"]) == {"A"}  # B has no valid adduct
    rows = class2eval.sample_query_rows(meta, meta.index, np.array([9]), seed=0)
    assert len(rows) == 5


def test_reciprocal_rank_by_key():
    assert class2eval.reciprocal_rank_by_key(["X", "T"], "T") == 0.5
    assert class2eval.reciprocal_rank_by_key(["X"] * 25 + ["T"], "T") == 0.0
    assert class2eval.reciprocal_rank_by_key([], "T") == 0.0


def _tiny_pool(tmp_path, keys, sources, masses):
    frame = pd.DataFrame({"inchikey14": keys, "smiles": keys, "neutral_mass": masses, "source": sources})
    fps = np.zeros((len(keys), 256), np.uint8)
    pool_mod.save_pool(frame, fps, tmp_path)
    return pool_mod.load_pool(tmp_path)


def test_pool_exclusions_only_keeps_coconut_truths(tmp_path):
    pool = _tiny_pool(tmp_path, ["T1", "T2"], ["coconut", "train"], [1.0, 2.0])
    assert class2eval.pool_exclusions({"T1", "T2", "T3"}, pool) == frozenset({"T2", "T3"})


def test_check_no_leaks_flags_both_routes_and_is_fast_on_object_keys():
    held = {f"K{i}" for i in range(50_000)}
    keys = np.array([f"R{i}" for i in range(50_000)] + ["K7"], dtype=object)
    index = analogs.AnalogIndex(keys, np.zeros(len(keys)), fastsim.pack_spectra([], []), np.zeros((len(keys), 256), np.uint8))
    start = time.perf_counter()
    result = class2eval.check_no_leaks({"K1": [("K1", 0.9)], "K2": [("R3", 0.8)]}, index, held)
    assert time.perf_counter() - start < 2.0
    assert result["lib_leaks"] == ["K1"]
    assert result["analog_leaks"] == ["K7"]


def test_score_arms_padding_table_must_not_contain_truth(tmp_path):
    pool = _tiny_pool(tmp_path, ["T", "X"], ["train", "coconut"], [100.0, 100.0002])
    index = analogs.AnalogIndex(np.empty(0, object), np.empty(0), fastsim.pack_spectra([], []), np.empty((0, 256), np.uint8))
    evidence = {"T": channel2.MoleculeEvidence(100.0, pool_mod.window(pool, 100.0, 8.5), np.empty(0, np.int64), np.empty(0))}
    padding = pd.DataFrame({"inchikey14": ["X", "T"], "neutral_mass": [100.0002, 100.0]})
    exclude = frozenset({"T"})
    result = class2eval.score_arms(evidence, {}, pool, index, channel2.Channel2Params(), padding, exclude)
    assert set(result["arm"]) == {"channel1", "mass_only", "channel2"}
    assert (result["rr"] == 0.0).all()  # T excluded from the pool AND from padding


def test_gate_requires_ci_above_zero_and_mean_above_floor():
    rows = []
    for i in range(200):
        rows.append({"molecule": f"m{i}", "arm": "channel1", "rr": 0.1})
        rows.append({"molecule": f"m{i}", "arm": "channel2", "rr": 0.1 + (0.05 if i % 2 else 0.03)})
    result = class2eval.gate(pd.DataFrame(rows))
    assert result["passed"] and result["ci_low"] > 0 and abs(result["mean"] - 0.04) < 1e-9
    tiny = pd.DataFrame(rows).assign(rr=lambda f: np.where(f["arm"] == "channel2", f["rr"] - 0.035, f["rr"]))
    assert not class2eval.gate(tiny)["passed"]  # mean 0.005 < noise floor
```

- [ ] **Step 2: Run to verify failure**

Run: `$PY -m pytest tests/test_class2eval.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.class2eval'`.

- [ ] **Step 3: Implement `src/class2eval.py`**

```python
"""Leak-free Class-2 harness for Channel 2 (spec Section 2).

Reference definition: Class 2 = no public MS/MS spectrum, structure in
PubChem or COCONUT. Substitute: train molecules whose spectra are ALL
removed from every reference, with the truth kept in the pool only if its
pool source is COCONUT. Membership checks use Python sets (inchikey14
arrays are object dtype; np.isin on them is quadratic -- see the Task 9
incident in README).
"""
import numpy as np
import pandas as pd

from src import channel2, config, evaluate, features, submission

TUNING_LIBS = ("riken", "massbank", "mona", "msdial", "gnps")
REPORT_LIB = "enveda-np-examples"
NOISE_FLOOR = 0.0118


def report_cohort(meta: pd.DataFrame) -> list[str]:
    return sorted(set(meta.loc[meta["ingest_lib"] == REPORT_LIB, "inchikey14"]))


def tuning_cohort(meta: pd.DataFrame, n: int = 1500, seed: int = config.RANDOM_STATE) -> list[str]:
    keys = set(meta.loc[meta["ingest_lib"].isin(TUNING_LIBS), "inchikey14"]) - set(report_cohort(meta))
    keys = sorted(keys)
    if len(keys) <= n:
        return keys
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(np.array(keys, dtype=object), size=n, replace=False).tolist())


def sample_query_rows(meta: pd.DataFrame, candidate_rows: pd.Index, counts: np.ndarray, seed: int) -> pd.Index:
    """Per molecule among `candidate_rows` (valid adducts only): draw k from
    the test's spectra-per-molecule `counts`, keep min(k, available) rows."""
    subset = meta.loc[candidate_rows]
    mass = features.neutral_mass(subset["precursor_mz"].to_numpy(), subset["adduct"].to_numpy())
    subset = subset.loc[~np.isnan(mass)]
    rng = np.random.default_rng(seed)
    kept = []
    for _key, labels in sorted(subset.groupby("inchikey14", sort=False).groups.items()):
        labels = np.asarray(labels)
        k = min(int(rng.choice(counts)), len(labels))
        kept.append(rng.choice(labels, size=k, replace=False))
    return pd.Index(np.sort(np.concatenate(kept))) if kept else pd.Index([], dtype=np.int64)


def pool_exclusions(held_out: set, pool) -> frozenset:
    """Held-out truths that must NOT be candidates: anything whose pool
    source is not COCONUT (its presence would come only from train)."""
    excluded = set()
    for key in held_out:
        row = pool.row_of.get(key)
        if row is None or pool.source[row] != "coconut":
            excluded.add(key)
    return frozenset(excluded)


def check_no_leaks(lib_predictions: dict, index, held_out: set) -> dict:
    lib_leaks = sorted(mid for mid, ranked in lib_predictions.items() if any(key == mid for key, _ in ranked))
    analog_leaks = sorted({key for key in index.inchikey14 if key in held_out})
    return {"lib_leaks": lib_leaks, "analog_leaks": analog_leaks}


def reciprocal_rank_by_key(ranked: list, truth: str, k: int = config.TOPN) -> float:
    for rank, key in enumerate(ranked[:k], start=1):
        if key == truth:
            return 1.0 / rank
    return 0.0


def score_arms(evidence, lib_predictions, pool, index, params, padding_table, exclude) -> pd.DataFrame:
    """RR of the truth for each molecule under the three arms of the gate.
    `padding_table` must already exclude held-out structures (Review Focus
    1); `exclude` is applied to both the pool and the padding keys."""
    padding_table = padding_table[~padding_table["inchikey14"].isin(exclude)]
    rows = []
    for truth, ev in evidence.items():
        lib_ranked = [key for key, _ in lib_predictions.get(truth, [])]
        arms = {
            "channel1": lib_ranked,
            "mass_only": channel2.mass_only_ranking(ev, pool, exclude),
            "channel2": channel2.rank_evidence(ev, pool, index, dict(lib_predictions.get(truth, [])), params, exclude),
        }
        for arm, ranked in arms.items():
            padded = submission.pad_with_nearest_mass(ranked, ev.target_mass, padding_table)
            rows.append({"molecule": truth, "arm": arm, "rr": reciprocal_rank_by_key(padded, truth)})
    return pd.DataFrame(rows, columns=["molecule", "arm", "rr"])


def gate(
    per_molecule: pd.DataFrame,
    candidate: str = "channel2",
    baseline: str = "channel1",
    noise_floor: float = NOISE_FLOOR,
    seed: int = config.RANDOM_STATE,
) -> dict:
    """Pre-registered rule (spec Section 2.5): 95% bootstrap CI of the
    paired per-molecule delta entirely above 0 AND mean above the noise
    floor. `per_molecule` has one rr per (molecule, arm), already averaged
    over draws."""
    wide = per_molecule.pivot_table(index="molecule", columns="arm", values="rr", aggfunc="mean")
    deltas = (wide[candidate] - wide[baseline]).to_numpy()
    ci_low, ci_high = evaluate.paired_bootstrap_ci(deltas, random_state=seed)
    mean = float(deltas.mean())
    return {"mean": mean, "ci_low": ci_low, "ci_high": ci_high, "n": len(deltas), "passed": ci_low > 0 and mean > noise_floor}
```

- [ ] **Step 4: Run to verify pass**

Run: `$PY -m pytest tests/test_class2eval.py -v` — Expected: 7 passed.

- [ ] **Step 5: Full suite and commit**

Run: `$PY -m pytest -q` — Expected: all pass.

```bash
git add src/class2eval.py tests/test_class2eval.py
git commit -m "Add the leak-free Class-2 harness plumbing for Channel 2

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: notebook `03_channel2_analogs.ipynb` — setup, tuning evidence, tuning grid (collaborative)

**Files:**
- Create: `notebooks/03_channel2_analogs.ipynb`
- Scratchpad only: `<scratchpad>/reduced/` sample for Claude's smoke test.

Every section gets the four Spanish markdown parts; parts 3-4 are filled only from the user's pasted outputs.

- [ ] **Step 1: Build a reduced sample for smoke-testing (ask first)**

Ask the user for permission (their kernel should be idle), then run a scratchpad script that uses only `data.load_metadata` + `data.load_rows_by_position` to write `<scratchpad>/reduced/train_small.parquet`: all rows of 60 tuning-cohort molecules, 30 report-cohort molecules, **the 3 structures with the most rows** (`meta.groupby("inchikey14").size().nlargest(3)` — hub molecules, filtered in by key), plus every representative row (`analogs.representative_rows`) for structures within ±200 Da of those molecules' masses, capped at 20,000 rows. Keep `inchikey14` as object dtype.

- [ ] **Step 2: Write section 1 — setup**

Code cell:

```python
import time
import numpy as np
import pandas as pd
from src import analogs, candidates, channel1, channel2, class2eval, config, data, submission
from src import pool as pool_mod

TRAIN = config.TRAIN_PARQUET
meta = data.load_metadata(TRAIN)
pool = pool_mod.load_pool()
counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
print(f"meta {len(meta):,} rows | pool {len(pool.inchikey14):,} | test counts mean {counts.mean():.2f}")
print(pd.Series(pool.source).value_counts())
```

- [ ] **Step 3: Write section 2 — gather evidence for a cohort (tuning cohort first)**

Code cell defining one function used for every cohort (kept in the notebook until it wins; it only wires graduated `src/` pieces). `keep_ref` decides which train rows stay as references: Class 2 removes every row of the held-out molecules; the Class-1 check (Task 8) removes only `enveda-np-examples`' own rows.

```python
from src import features

SPEC_COLS = ["inchikey14", "precursor_mz", "adduct", "ms2_mzs", "ms2_normalized_intensities"]
WIDEST = channel2.Channel2Params(analog_window_da=200.0, n_analog=200)


def collect(held_out, query_libs, keep_ref, check_leaks=True, draws=5):
    t0 = time.time()
    held = set(held_out)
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
    reach = candidates.reachable_row_mask(ref_mass[ok][order], query_mass, 8.5)
    lib_rows = ref_meta.index[ok][order][reach]
    library = candidates.build_reference_library(
        data.load_rows_by_position(TRAIN, lib_rows, columns=SPEC_COLS), entropy_weight=True
    )
    print(f"[{time.time()-t0:6.0f}s] channel-1 library: {len(lib_rows):,} rows", flush=True)

    rep = analogs.representative_rows(ref_meta)
    index = analogs.build_analog_index(data.load_rows_by_position(TRAIN, rep, columns=SPEC_COLS), pool)
    print(f"[{time.time()-t0:6.0f}s] analog index: {len(index.inchikey14):,} structures", flush=True)

    runs = []
    for d, rows in enumerate(draw_rows):
        q = query_df.loc[rows]
        lib_pred = channel1.predict_channel1(q, library)
        if check_leaks:
            leaks = class2eval.check_no_leaks(lib_pred, index, held)
            assert not leaks["lib_leaks"] and not leaks["analog_leaks"], leaks
        t_draw = time.time()
        evidence = {mid: channel2.gather_evidence(g, pool, index, WIDEST) for mid, g in q.groupby("molecule_id")}
        realized = q.groupby("molecule_id").size().mean()
        runs.append({"lib": lib_pred, "evidence": evidence, "realized_mean": realized})
        print(f"[{time.time()-t0:6.0f}s] draw {d}: {len(evidence)} molecules, realized spectra/molecule "
              f"{realized:.2f}, evidence {(time.time()-t_draw)/max(len(evidence),1):.2f} s/molecule", flush=True)
    padding = submission.structure_mass_table(meta.loc[keep_ref])
    return runs, index, padding


tuning_keys = class2eval.tuning_cohort(meta)
tuning_runs, tuning_index, tuning_padding = collect(
    tuning_keys, class2eval.TUNING_LIBS, keep_ref=~meta["inchikey14"].isin(set(tuning_keys))
)
tuning_exclude = class2eval.pool_exclusions(set(tuning_keys), pool)
print(f"truths excluded from pool (not in COCONUT): {len(tuning_exclude)}/{len(tuning_keys)}")
```

Smoke-test the whole cell against `<scratchpad>/reduced/train_small.parquet` (set `TRAIN` to it and `meta = data.load_metadata(TRAIN)`), with `draws=2` and the cohort restricted to the sample's molecules. Record the smoke run's seconds per molecule and the projection to the full tuning cohort in the markdown's "Qué hallazgo buscamos" cell as the expected runtime.

- [ ] **Step 4: Write section 3 — tuning grid**

```python
grid = [
    channel2.Channel2Params(analog_window_da=win, n_analog=n, sim_power=p, w=w)
    for win in (100.0, 200.0) for n in (50, 100, 200) for p in (1.0, 2.0, 3.0, 4.0, 6.0) for w in (0.25, 0.5, 1.0, 2.0, 4.0)
]
results = []
for params in grid:
    per_draw = []
    for run in tuning_runs:
        scored = class2eval.score_arms(run["evidence"], run["lib"], pool, tuning_index, params, tuning_padding, tuning_exclude)
        per_draw.append(scored[scored["arm"] == "channel2"]["rr"].mean())
    results.append({**params.__dict__, "mrr": float(np.mean(per_draw)), "sd_draws": float(np.std(per_draw))})
tuning = pd.DataFrame(results).sort_values("mrr", ascending=False)
top = tuning.iloc[0]
best = channel2.Channel2Params(
    analog_window_da=float(top["analog_window_da"]), n_analog=int(top["n_analog"]),
    sim_power=float(top["sim_power"]), w=float(top["w"]),
)
print(tuning.head(15).to_string())
print("baseline arms on tuning cohort:")
print(pd.concat([class2eval.score_arms(r["evidence"], r["lib"], pool, tuning_index, best, tuning_padding, tuning_exclude) for r in tuning_runs]).groupby("arm")["rr"].mean())
```

Selection rule (fixed now, written in the markdown before running): pick the configuration with the highest mean channel2 MRR over draws on the tuning cohort; if the top configurations are within one `sd_draws` of each other, prefer the one closest to top-1's (200, 100, 4.0) — fewer departures from the source.

- [ ] **Step 5: Hand over, fill findings, commit**

The user restarts the kernel and runs sections 1-3, pasting the outputs. Fill "Qué hallazgo hemos encontrado" / "Qué significa para el proyecto" from those outputs only. Commit:

```bash
git add notebooks/03_channel2_analogs.ipynb
git commit -m "Channel 2 notebook: tuning-cohort evidence and parameter grid

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: notebook — report-cohort gate, Class-1 check, runtime (collaborative)

**Files:**
- Modify: `notebooks/03_channel2_analogs.ipynb`, `README.md`

- [ ] **Step 1: Write section 4 — report cohort (Class 2), gate**

```python
report_keys = class2eval.report_cohort(meta)
report_runs, report_index, report_padding = collect(
    report_keys, (class2eval.REPORT_LIB,), keep_ref=~meta["inchikey14"].isin(set(report_keys))
)
report_exclude = class2eval.pool_exclusions(set(report_keys), pool)
in_window = np.mean([any(pool.inchikey14[i] == mid for i in ev.candidates) for mid, ev in report_runs[0]["evidence"].items()])
print(f"pool recall (truth within ±8.5 ppm, before exclusion): {in_window:.3f}; excluded (not in COCONUT): {len(report_exclude)}")
for label, excl in (("truth only if in COCONUT", report_exclude), ("truth always present", frozenset())):
    scored = pd.concat([class2eval.score_arms(r["evidence"], r["lib"], pool, report_index, best, report_padding, excl) for r in report_runs])
    per_molecule = scored.groupby(["molecule", "arm"], as_index=False)["rr"].mean()
    print(label, per_molecule.groupby("arm")["rr"].mean().round(4).to_dict())
    print("  gate:", class2eval.gate(per_molecule))
```

The gate that counts is the "truth only if in COCONUT" line. Write the rule in the markdown before running (copy of Global Constraints).

- [ ] **Step 2: Write section 5 — Class-1 regression check**

Class-1 condition on `enveda-np-examples`: only that library's rows leave the references (other libraries' spectra of the same molecules stay), as in `evalsets.build_np_examples_query_set`. Leak checks are off (Channel 1 is supposed to find them here) and nothing is excluded from the pool:

```python
class1_runs, class1_index, class1_padding = collect(
    class2eval.report_cohort(meta),
    (class2eval.REPORT_LIB,),
    keep_ref=meta["ingest_lib"] != class2eval.REPORT_LIB,
    check_leaks=False,
)
scored = pd.concat(
    [class2eval.score_arms(r["evidence"], r["lib"], pool, class1_index, best, class1_padding, frozenset()) for r in class1_runs]
)
per_molecule = scored.groupby(["molecule", "arm"], as_index=False)["rr"].mean()
print(per_molecule.groupby("arm")["rr"].mean().round(4).to_dict())
g = class2eval.gate(per_molecule, noise_floor=-np.inf)
print("class-1 check (fails only if ci_high < 0):", g)
```

- [ ] **Step 3: Write section 6 — runtime projection**

Print seconds per molecule from the report-cohort `collect` log lines (gather-evidence part only, per draw) and project to 400 molecules; the Kaggle rehearsal (Task 9) is the real measurement.

- [ ] **Step 4: Hand over, fill findings, record in README**

After the user runs sections 4-6 and pastes outputs, fill findings. Add a README Progress bullet with: tuning winner, report-cohort MRR per arm (both trap variants), gate result with CI, Class-1 check, runtime. **If the gate fails:** log it as a negative result in README, stop, and discuss with the user before Task 9 — do not tune on the report cohort.

```bash
git add notebooks/03_channel2_analogs.ipynb README.md
git commit -m "Channel 2 gate on the report cohort, Class-1 check and runtime

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9: submission entrypoint + Kaggle kernel (only if the gate passed)

**Files:**
- Modify: `src/submission.py`
- Create: `kaggle/channel2_submission/channel2_submission.py`, `kaggle/channel2_submission/kernel-metadata.json`, `kaggle/pool_dataset/dataset-metadata.json`
- Modify: `kaggle/README.md`
- Test: `tests/test_submission.py`

**Interfaces:**
- Consumes: everything above; `best` parameters from Task 8 (hard-coded as the new `Channel2Params` defaults **only if** they differ from the current defaults — update `channel2.Channel2Params` defaults and its tests in the same commit).
- Produces: `build_channel2_submission(train_path: Path, test_path: Path, pool_dir: Path, params: channel2.Channel2Params = channel2.Channel2Params(), topn: int = config.TOPN, log=print) -> pd.DataFrame`.

- [ ] **Step 1: Write the failing test** (append to `tests/test_submission.py`)

```python
def test_build_channel2_submission_end_to_end(tmp_path):
    from src import pool as pool_mod

    train = pd.DataFrame(
        {
            "ingest_lib": ["lib"] * 2,
            "adduct": ["[M+H]+"] * 2,
            "inchikey14": ["AAAA", "RRRR"],
            "normalized_smiles": ["CCO", "CCCO"],
            "precursor_mz": [100.0 + PROTON, 86.0 + PROTON],
            "num_peaks": [2, 2],
            "ms2_mzs": [[50.0, 60.0], [60.0, 90.0]],
            "ms2_normalized_intensities": [[1.0, 0.5], [1.0, 0.5]],
            "collision_energy_ev": [[20.0]] * 2,
        }
    )
    test = pd.DataFrame(
        {
            "molecule_id": ["m1", "m2", "m3"],
            "precursor_mz": [100.0 + PROTON, 200.0 + PROTON, 50.0],
            "adduct": ["[M+H]+", "[M+H]+", "[M+2H]2+"],
            "ms2_mzs": [[50.0, 60.0], [74.0, 104.0], [40.0]],
            "ms2_normalized_intensities": [[1.0, 0.5], [1.0, 0.5], [1.0]],
        }
    )
    train.to_parquet(tmp_path / "train.parquet")
    test.to_parquet(tmp_path / "test.parquet")
    dense = np.zeros((3, 2048), np.uint8)
    dense[0, [1, 2]] = 1
    dense[1, [1, 2]] = 1
    dense[2, [1, 2, 3]] = 1
    frame = pd.DataFrame(
        {
            "inchikey14": ["AAAA", "RRRR", "XXXX"],
            "smiles": ["CCO", "CCCO", "CCCCO"],
            "neutral_mass": [100.0, 86.0, 200.0],
            "source": ["train", "train", "coconut"],
        }
    )
    pool_mod.save_pool(frame, np.packbits(dense, axis=1), tmp_path / "pool")

    result = submission.build_channel2_submission(
        tmp_path / "train.parquet", tmp_path / "test.parquet", tmp_path / "pool", topn=3, log=lambda _m: None
    )

    assert result["molecule_id"].tolist() == ["m1", "m2", "m3"]
    assert result.loc[0, "smiles"].split(";")[0] == "CCO"  # library match
    assert result.loc[1, "smiles"].split(";")[0] == "CCCCO"  # the only pool candidate in m2's window
    assert result.loc[2, "smiles"] == submission.FALLBACK_SMILES
    assert (result["smiles"].str.len() > 0).all()
```

- [ ] **Step 2: Run to verify failure**

Run: `$PY -m pytest tests/test_submission.py::test_build_channel2_submission_end_to_end -v`
Expected: FAIL — `AttributeError: module 'src.submission' has no attribute 'build_channel2_submission'`.

- [ ] **Step 3: Implement** (append to `src/submission.py`; add `analogs, channel2` and `pool as pool_mod` to its imports)

```python
def build_channel2_submission(
    train_path: Path,
    test_path: Path,
    pool_dir: Path,
    params: channel2.Channel2Params | None = None,
    ppm_window: float = 8.5,
    topn: int = config.TOPN,
    log=print,
) -> pd.DataFrame:
    """Channel 1 + Channel 2 (spec Section 3.2): same Channel 1 steps as
    `build_channel1_submission`, then pool candidates ranked by
    `channel2.rank_evidence`, padded by nearest mass and formatted."""
    params = params or channel2.Channel2Params()
    test_df = pd.read_parquet(test_path)
    log(f"test: {len(test_df):,} spectra, {test_df['molecule_id'].nunique():,} molecules")

    meta = data.load_metadata(train_path)
    train_mass = features.neutral_mass(meta["precursor_mz"].to_numpy(), meta["adduct"].to_numpy())
    test_mass = features.neutral_mass(test_df["precursor_mz"].to_numpy(), test_df["adduct"].to_numpy())
    valid_positions = np.flatnonzero(~np.isnan(train_mass))
    order = valid_positions[np.argsort(train_mass[valid_positions], kind="stable")]
    positions = order[candidates.reachable_row_mask(train_mass[order], test_mass, ppm_window)]
    library_df = data.load_rows_by_position(train_path, positions)
    library = candidates.build_reference_library(library_df, entropy_weight=True)
    del library_df
    lib_predictions = channel1.predict_channel1(test_df, library, ppm_window=ppm_window, entropy_weight=True)
    del library
    log(f"channel 1 done: {len(lib_predictions):,} molecules with library candidates")

    pool = pool_mod.load_pool(pool_dir)
    rep_df = data.load_rows_by_position(train_path, analogs.representative_rows(meta))
    index = analogs.build_analog_index(rep_df, pool)
    del rep_df
    log(f"pool {len(pool.inchikey14):,} structures; analog index {len(index.inchikey14):,}")

    ranked = channel2.predict_channel2(test_df, pool, index, lib_predictions, params)
    log("channel 2 done")

    structure_table = structure_mass_table(meta)
    masses = molecule_masses(test_df)
    ranked_keys = {
        molecule_id: pad_with_nearest_mass(ranked.get(molecule_id, []), masses.get(molecule_id, np.nan), structure_table, topn)
        for molecule_id in test_df["molecule_id"].unique()
    }
    smiles_lookup = channel1.inchikey14_to_smiles(meta)
    smiles_lookup.update(zip(pool.inchikey14, pool.smiles))
    return format_submission(test_df["molecule_id"], ranked_keys, smiles_lookup, topn)
```

- [ ] **Step 4: Run to verify pass, then full suite**

Run: `$PY -m pytest tests/test_submission.py -v` then `$PY -m pytest -q` — Expected: all pass.

- [ ] **Step 5: Kaggle files**

`kaggle/pool_dataset/dataset-metadata.json`:

```json
{
  "title": "casmi2026-pool",
  "id": "alherma7/casmi2026-pool",
  "licenses": [{"name": "CC0-1.0"}]
}
```

`kaggle/channel2_submission/kernel-metadata.json`:

```json
{
  "id": "alherma7/casmi2026-channel2-submission",
  "title": "casmi2026-channel2-submission",
  "code_file": "channel2_submission.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": false,
  "enable_tpu": false,
  "enable_internet": false,
  "dataset_sources": ["alherma7/casmi2026-src", "alherma7/casmi2026-pool"],
  "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
  "kernel_sources": []
}
```

`kaggle/channel2_submission/channel2_submission.py`: copy `kaggle/channel1_submission/channel1_submission.py` exactly, changing only the call to:

```python
frame = submission.build_channel2_submission(
    find_one("train.parquet"),
    find_one("test.parquet"),
    find_one("pool.parquet").parent,
    log=lambda message: print(f"[{time.time() - start:7.1f}s] {message}", flush=True),
)
```

and the docstring's first line to "Kaggle submission notebook: Channel 1 + Channel 2 (analog propagation)." Add the pool dataset's upload step to `kaggle/README.md` (same staging recipe; `cd` into the staging folder's parent and pass a relative `-p` path — the Kaggle CLI breaks on absolute Windows paths).

- [ ] **Step 6: Commit**

```bash
git add src/submission.py tests/test_submission.py kaggle/
git commit -m "Add the Channel 1 + 2 submission entrypoint and its Kaggle kernel

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 10: Kaggle rehearsal and submission (each action approved by the user)

- [ ] **Step 1: Upload** — ask the user, then: new version of `alherma7/casmi2026-src` (with the new `src/*.py`), and create `alherma7/casmi2026-pool` from `data/processed/pool/{pool.parquet,fingerprints.npy}`. Give both dataset links.
- [ ] **Step 2: Rehearsal** — ask, then `kaggle kernels push -p kaggle/channel2_submission`; poll status in the background; give the kernel link. Download output + log.
- [ ] **Step 3: Checks on the rehearsal output**, reported to the user:
  - total runtime from the log, projected against 9 h;
  - format: 400 rows, ids equal to the test's, no duplicates/nulls, ≤ 25 guesses, no empty guesses (same snippet as the first submission);
  - Channel 1 consistency: among visible-test molecules whose Channel 1 top score ≥ 0.9, the share whose top-1 SMILES differs from the Channel 1 submission's (`kaggle kernels output alherma7/casmi2026-channel1-submission`). Report it; if > 5%, investigate before submitting (the visible test is drug-like `enveda-180`, all Class 1 — Channel 2 should rarely overturn a strong library hit).
- [ ] **Step 4: Submit** — ask for explicit approval, then
  `kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k alherma7/casmi2026-channel2-submission -v <version> -f submission.csv -m "Channel 1 + 2: analog propagation (<best params>)"`. Give the submissions page link; the user reports the score.
- [ ] **Step 5: Record** — README Progress bullet with the LB score next to 0.151 and the harness numbers; mark this plan's tasks done; commit.

```bash
git add README.md docs/superpowers/plans/2026-09-23-casmi-channel2-analogs.md
git commit -m "Record the Channel 2 submission's public LB score

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
