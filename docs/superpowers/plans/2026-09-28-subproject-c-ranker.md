# Sub-project C: Trained Candidate Ranker — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the hand-weighted ordering of Channel 2's ungated candidates with a LightGBM lambdarank model trained on molecules FPNet never saw, and measure it on the public LB against 0.317.

**Architecture:** `channel2.candidate_arrays` computes the per-candidate arrays once; `ranker_features.candidate_features` turns them into a fixed 16-column table used identically by the offline dataset builder and by the submission; `ranker` trains/saves/loads the model and orders candidates (library gate first, then model score, ties by mass error); `ranker_eval` does folds, per-group RR, OOF cross-validation and paired deltas for notebook 06.

**Tech Stack:** Python 3 (`casmi2026` env: `C:\Users\alher\anaconda3\envs\casmi2026\python.exe`), pandas 3.0.5, numpy, LightGBM (pip), pytest, RDKit-free (all inputs already computed), Kaggle CLI.

**Spec:** `docs/superpowers/specs/2026-09-28-subproject-c-ranker-design.md`

## Global Constraints

- Python: always `C:\Users\alher\anaconda3\envs\casmi2026\python.exe` (the PATH `python` is a broken base Anaconda). Run tests with `& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" -m pytest ...` from the repo root.
- **Never run conda operations.** `lightgbm` is installed with pip into the `casmi2026` env.
- Never load the full `train.parquet` spectra in a smoke test or a script run by the implementer; the real dataset build (Task 6) and notebook 06 (Task 7) are run **by the user**.
- Membership tests on inchikey14 use Python sets or pandas `isin`, never `np.isin` on object arrays (README Task 9 incident).
- Gate: `channel2.SHIPPED_PARAMS.gate_tau` (0.8) stays; the ranker only orders ungated candidates. Class-2 condition for every training/evaluation molecule.
- Excluded features: any "is a train structure" or "is in COCONUT / curated DB" flag.
- Fixed hyperparameters: `num_leaves=15`, `min_data_in_leaf=50`, `learning_rate=0.05`, `feature_fraction=0.8`, `lambdarank_truncation_level=25`, `seed=config.RANDOM_STATE`.
- 5 query draws (seeds 0-4), spectra per molecule sampled from the test's distribution (`class2eval.sample_query_rows`).
- No Kaggle GPU in this plan. Every Kaggle push/submit needs the user's OK and the web URL shared (memory: Kaggle actions).
- Adopt the ranker only if public LB > 0.319 (0.317 + 0.002). One change per submission.
- Notebooks in Spanish, 4-part format ("Qué analizamos / Qué hallazgo buscamos / Qué hallazgo hemos encontrado / Qué significa para el proyecto"); the user runs cells, Claude fills findings.
- Commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Branch: `subproject-c-ranker`.

## Review Focus

1. A molecule whose FPNet logits are `None` (no usable peaks) in the submission path: the model path must still rank it (fp features = 0, `fp_rank = n`), not crash — test in Task 4.
2. A molecule with no analog inside the window (Tanimoto matrix with 0 columns): features must be finite zeros — test in Task 2.
3. A molecule where every candidate is gated, or with a single candidate: ordering must equal today's — test in Task 3.
4. Channel 1 hits outside the ppm window (added by `_candidates`, large mass error) must stay candidates in the model path — test in Task 1.
5. A saved model whose feature list differs from the code's `FEATURES` (code drift between training and Kaggle): `ranker.load` must raise — test in Task 3; plus the Kaggle self-check on a saved feature sample (Task 8).

---

### Task 1: `lightgbm` install + `channel2.candidate_arrays`

**Files:**
- Modify: `environment.yml` (pip section)
- Modify: `src/channel2.py` (add `CandidateArrays`, `candidate_arrays`)
- Test: `tests/test_channel2.py`

**Interfaces:**
- Produces: `channel2.CandidateArrays(keys: np.ndarray[object], lib: np.ndarray[float64], tanimoto: np.ndarray (n_candidates, n_analogs), analog_sims: np.ndarray (clipped >= 0), fp: np.ndarray | None (raw f.z), mass_error: np.ndarray (Da))` and `channel2.candidate_arrays(evidence, pool, index, lib_hits: dict, params, exclude=frozenset(), z=None, fp_packed=None) -> CandidateArrays`.

- [ ] **Step 1: Install LightGBM with pip (never conda)**

```powershell
& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" -m pip install lightgbm
& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" -c "import lightgbm, numpy, sklearn, pandas; print(lightgbm.__version__, numpy.__version__, sklearn.__version__, pandas.__version__)"
```
Expected: prints versions; numpy/sklearn/pandas unchanged (sklearn 1.9.1, pandas 3.0.5). If pip wants to change numpy/scipy, stop and tell the user.

- [ ] **Step 2: Pin it in `environment.yml`**

Add under the `- pip:` list, next to `scikit-learn==1.9.1`, the exact version printed in Step 1:
```yaml
    - lightgbm==<version printed in Step 1>
```

- [ ] **Step 3: Write the failing tests** (append to `tests/test_channel2.py`)

```python
def test_candidate_arrays_match_the_formula_inputs(tmp_path):
    pool, index, query = _setup(tmp_path)
    params = channel2.Channel2Params()
    evidence = channel2.gather_evidence(query, pool, index, params)
    arrays = channel2.candidate_arrays(evidence, pool, index, {"Y": 0.3}, params)
    assert arrays.keys.tolist() == ["X", "Y"]
    assert arrays.lib.tolist() == [0.0, 0.3]
    assert arrays.tanimoto.shape == (2, 1) and arrays.fp is None
    expected = channel2.analog_scores(pool.fingerprints[[1, 2]], index.fingerprints, evidence.analog_sims, params.sim_power)
    assert np.allclose((arrays.tanimoto * arrays.analog_sims ** params.sim_power).max(axis=1), expected)
    assert np.allclose(arrays.mass_error, np.abs(pool.neutral_mass[[1, 2]] - evidence.target_mass))


def test_candidate_arrays_keep_library_hits_outside_the_window_and_no_analogs(tmp_path):
    pool, index, query = _setup(tmp_path)
    params = channel2.Channel2Params(analog_window_da=1.0)  # R is 14 Da away: no analog
    evidence = channel2.gather_evidence(query, pool, index, params)
    arrays = channel2.candidate_arrays(evidence, pool, index, {"R": 0.95}, params)
    assert set(arrays.keys) == {"R", "X", "Y"}
    assert arrays.tanimoto.shape == (3, 0) and arrays.analog_sims.shape == (0,)


def test_candidate_arrays_fp_scores(tmp_path):
    pool, index, query = _setup(tmp_path)
    fp_packed = np.packbits(np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 1, 1]], np.uint8), axis=1)
    z = np.array([-5.0, 5.0, 5.0, 5.0], np.float32)
    params = channel2.Channel2Params()
    evidence = channel2.gather_evidence(query, pool, index, params)
    arrays = channel2.candidate_arrays(evidence, pool, index, {}, params, z=z, fp_packed=fp_packed)
    assert arrays.fp.tolist() == [-5.0, 15.0]
```

- [ ] **Step 4: Run to verify they fail**

Run: `& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" -m pytest tests/test_channel2.py -k candidate_arrays -v`
Expected: FAIL with `AttributeError: module 'src.channel2' has no attribute 'candidate_arrays'`

- [ ] **Step 5: Implement** (in `src/channel2.py`, after `_candidates`)

```python
@dataclass
class CandidateArrays:
    """Per-candidate inputs of one molecule's ranking, shared by the formula-free model path of
    `rank_evidence` and the ranker dataset builder (sub-project C spec, Section 4.4)."""

    keys: np.ndarray
    lib: np.ndarray
    tanimoto: np.ndarray
    """(n_candidates, n_analogs): Tanimoto to the analogs kept by `_restrict_analogs`."""
    analog_sims: np.ndarray
    """Spectral similarity of each kept analog to the query, clipped at 0."""
    fp: np.ndarray | None
    """Raw FPNet `f . z` per candidate, or None without logits."""
    mass_error: np.ndarray
    """|candidate neutral mass - target mass| in Da."""


def candidate_arrays(
    evidence: MoleculeEvidence,
    pool: CandidatePool,
    index: AnalogIndex,
    lib_hits: dict,
    params: Channel2Params,
    exclude: frozenset = frozenset(),
    z=None,
    fp_packed=None,
) -> CandidateArrays:
    cand = _candidates(evidence, pool, exclude, lib_hits)
    keys = pool.inchikey14[cand]
    rows, sims = _restrict_analogs(evidence, index, params)
    if len(cand) and len(rows):
        tanimoto = pool_mod.tanimoto(pool.fingerprints[cand], index.fingerprints[rows])
    else:
        tanimoto = np.zeros((len(cand), len(rows)))
    return CandidateArrays(
        keys=keys,
        lib=np.array([lib_hits.get(key, 0.0) for key in keys], dtype=np.float64),
        tanimoto=tanimoto,
        analog_sims=np.clip(np.asarray(sims, dtype=np.float64), 0.0, None),
        fp=fp_candidate_scores(cand, z, fp_packed),
        mass_error=np.abs(pool.neutral_mass[cand] - evidence.target_mass),
    )
```

- [ ] **Step 6: Run the whole suite**

Run: `& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" -m pytest -q`
Expected: all pass (230 existing + 3 new).

- [ ] **Step 7: Commit**

```powershell
git add environment.yml src/channel2.py tests/test_channel2.py
git commit -m "channel2.candidate_arrays: per-candidate ranking inputs shared by the ranker; lightgbm pinned (pip)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: `src/ranker_features.py`

**Files:**
- Create: `src/ranker_features.py`
- Test: `tests/test_ranker_features.py`

**Interfaces:**
- Consumes: `channel2.CandidateArrays`, `channel2.standardize`, `channel2.combined_score`, `channel2.Channel2Params`.
- Produces: `ranker_features.FEATURES: tuple[str, ...]` (16 names, fixed order) and `ranker_features.candidate_features(arrays: CandidateArrays, target_mass: float, n_spectra: int, params: Channel2Params) -> pd.DataFrame` (columns exactly `FEATURES`, dtype float32, one row per candidate, same order as `arrays.keys`).

- [ ] **Step 1: Write the failing tests**

```python
import dataclasses

import numpy as np
import pytest

from src import channel2, ranker_features
from src.channel2 import CandidateArrays

PARAMS = channel2.Channel2Params(sim_power=1.0, w=16.0, v=4.0, gate_tau=0.8)


def _arrays(fp=(1.0, 3.0, 2.0)):
    return CandidateArrays(
        keys=np.array(["A", "B", "C"], dtype=object),
        lib=np.array([0.0, 0.9, 0.0]),
        tanimoto=np.array([[0.5, 0.2], [0.1, 0.9], [0.0, 0.0]]),
        analog_sims=np.array([0.8, 0.5]),
        fp=None if fp is None else np.array(fp),
        mass_error=np.array([0.001, 0.002, 0.0]),
    )


def test_columns_order_and_dtype():
    out = ranker_features.candidate_features(_arrays(), 300.0, 3, PARAMS)
    assert list(out.columns) == list(ranker_features.FEATURES)
    assert len(ranker_features.FEATURES) == 16
    assert (out.dtypes == np.float32).all()
    assert np.isfinite(out.to_numpy()).all()


def test_values():
    out = ranker_features.candidate_features(_arrays(), 300.0, 3, PARAMS)
    assert np.allclose(out["analog_score"], [0.4, 0.45, 0.0])
    assert np.allclose(out["best_analog_tanimoto"], [0.5, 0.9, 0.0])
    assert np.allclose(out["sim_of_best_tanimoto_analog"], [0.8, 0.5, 0.0])
    assert out["fp_rank"].tolist() == [3.0, 1.0, 2.0]
    assert np.allclose(out["fp_gap_to_max"], [2.0, 0.0, 1.0])
    assert np.allclose(out["analog_gap_to_max"], [0.05, 0.0, 0.45])
    assert np.allclose(out["mass_error_ppm"], np.array([0.001, 0.002, 0.0]) / 300.0 * 1e6, rtol=1e-6)
    assert out["n_candidates"].tolist() == [3.0] * 3 and out["n_spectra"].tolist() == [3.0] * 3
    assert np.allclose(out["max_analog_sim"], 0.8) and np.allclose(out["max_lib"], 0.9)


def test_formula_score_is_the_shipped_formula_without_the_gate():
    arrays = _arrays()
    out = ranker_features.candidate_features(arrays, 300.0, 3, PARAMS)
    analog = np.array([0.4, 0.45, 0.0])
    ungated = dataclasses.replace(PARAMS, gate_tau=float("inf"))
    expected = channel2.combined_score(arrays.lib, analog, ungated, channel2.standardize(arrays.fp))
    assert np.allclose(out["formula_score"], expected, rtol=1e-6)


def test_missing_fpnet_logits():
    arrays = _arrays(fp=None)
    out = ranker_features.candidate_features(arrays, 300.0, 1, PARAMS)
    assert out["fp_raw"].tolist() == [0.0] * 3 and out["fp_z"].tolist() == [0.0] * 3
    assert out["fp_rank"].tolist() == [3.0] * 3 and out["fp_gap_to_max"].tolist() == [0.0] * 3
    expected = channel2.combined_score(arrays.lib, np.array([0.4, 0.45, 0.0]),
                                       dataclasses.replace(PARAMS, gate_tau=float("inf")), None)
    assert np.allclose(out["formula_score"], expected, rtol=1e-6)


def test_no_analogs_gives_zeros():
    arrays = dataclasses.replace(_arrays(), tanimoto=np.zeros((3, 0)), analog_sims=np.zeros(0))
    out = ranker_features.candidate_features(arrays, 300.0, 2, PARAMS)
    for col in ("analog_score", "best_analog_tanimoto", "sim_of_best_tanimoto_analog", "analog_gap_to_max", "max_analog_sim"):
        assert out[col].tolist() == [0.0] * 3


def test_single_and_empty_candidate_lists():
    one = CandidateArrays(np.array(["A"], dtype=object), np.array([0.0]), np.array([[0.3]]), np.array([0.5]),
                          np.array([2.0]), np.array([0.0]))
    out = ranker_features.candidate_features(one, 300.0, 1, PARAMS)
    assert out["fp_z"].tolist() == [0.0] and out["fp_rank"].tolist() == [1.0]
    empty = CandidateArrays(np.array([], dtype=object), np.zeros(0), np.zeros((0, 2)), np.array([0.5, 0.4]),
                            None, np.zeros(0))
    out = ranker_features.candidate_features(empty, 300.0, 1, PARAMS)
    assert out.shape == (0, 16) and list(out.columns) == list(ranker_features.FEATURES)
```

- [ ] **Step 2: Run to verify they fail**

Run: `& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" -m pytest tests/test_ranker_features.py -v`
Expected: FAIL with `ImportError: cannot import name 'ranker_features'`

- [ ] **Step 3: Implement `src/ranker_features.py`**

```python
"""Candidate features for the trained ranker (sub-project C spec, Section 4.1). One pure
function, used identically by the offline dataset builder and by the submission, so the model
never sees a feature computed two different ways. No "is a train structure" / "is in a curated
database" flag on purpose: a leak in our harness, and a membership prior that won locally and
lost on the LB for the 3rd-place team (RESOURCES.md, forum notes)."""
import dataclasses

import numpy as np
import pandas as pd

from src import channel2

FEATURES = (
    "lib", "mass_error_ppm",
    "analog_score", "best_analog_tanimoto", "sim_of_best_tanimoto_analog",
    "fp_raw", "fp_z", "fp_rank",
    "fp_gap_to_max", "analog_gap_to_max",
    "formula_score",
    "n_candidates", "n_spectra", "target_mass", "max_analog_sim", "max_lib",
)


def candidate_features(arrays: channel2.CandidateArrays, target_mass: float, n_spectra: int,
                       params: channel2.Channel2Params) -> pd.DataFrame:
    """One float32 row per candidate, columns `FEATURES`. Missing FPNet logits give fp_* = 0 and
    fp_rank = n (the formula drops the term then); no analog gives analog_* = 0."""
    n = len(arrays.lib)
    if n == 0:
        return pd.DataFrame({name: np.zeros(0, dtype=np.float32) for name in FEATURES})
    tan, sims = arrays.tanimoto, arrays.analog_sims
    if tan.shape[1]:
        analog = (tan * (sims ** params.sim_power)[None, :]).max(axis=1)
        best = tan.argmax(axis=1)
        best_tan = tan[np.arange(n), best]
        sim_best = np.where(best_tan > 0, sims[best], 0.0)
        max_sim = float(sims.max())
    else:
        analog = best_tan = sim_best = np.zeros(n)
        max_sim = 0.0
    if arrays.fp is None:
        fp_raw = fp_z = fp_gap = np.zeros(n)
        fp_rank = np.full(n, float(n))
        formula_fp = None
    else:
        fp_raw = np.asarray(arrays.fp, dtype=np.float64)
        fp_z = channel2.standardize(fp_raw)
        fp_rank = np.empty(n)
        fp_rank[np.argsort(-fp_raw, kind="stable")] = np.arange(1, n + 1)
        fp_gap = fp_raw.max() - fp_raw
        formula_fp = fp_z
    formula = channel2.combined_score(arrays.lib, analog, dataclasses.replace(params, gate_tau=float("inf")), formula_fp)
    columns = {
        "lib": arrays.lib,
        "mass_error_ppm": arrays.mass_error / target_mass * 1e6,
        "analog_score": analog,
        "best_analog_tanimoto": best_tan,
        "sim_of_best_tanimoto_analog": sim_best,
        "fp_raw": fp_raw,
        "fp_z": fp_z,
        "fp_rank": fp_rank,
        "fp_gap_to_max": fp_gap,
        "analog_gap_to_max": analog.max() - analog,
        "formula_score": formula,
        "n_candidates": np.full(n, float(n)),
        "n_spectra": np.full(n, float(n_spectra)),
        "target_mass": np.full(n, float(target_mass)),
        "max_analog_sim": np.full(n, max_sim),
        "max_lib": np.full(n, float(arrays.lib.max())),
    }
    return pd.DataFrame({name: np.asarray(columns[name], dtype=np.float32) for name in FEATURES})
```

- [ ] **Step 4: Run tests**

Run: `& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" -m pytest tests/test_ranker_features.py -v`
Expected: 6 PASS.

- [ ] **Step 5: Commit**

```powershell
git add src/ranker_features.py tests/test_ranker_features.py
git commit -m "ranker_features: fixed 16-column candidate table shared by training and submission" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: `src/ranker.py` (train, predict, order, save, load)

**Files:**
- Create: `src/ranker.py`
- Test: `tests/test_ranker.py`

**Interfaces:**
- Consumes: `ranker_features.FEATURES`, `channel2.GATE_BONUS`/`combined_score` (tests only).
- Produces:
  - `ranker.PARAMS: dict` (LightGBM params, Global Constraints values)
  - `ranker.group_sizes(group_ids) -> np.ndarray` (raises `ValueError` if rows of a group are not contiguous)
  - `ranker.train(frame: pd.DataFrame, feature_names=FEATURES, num_boost_round: int = 2000, valid: pd.DataFrame | None = None, early_stopping_rounds: int = 100) -> lightgbm.Booster` — `frame` has the feature columns + `label` (0/1) + `group` (int, contiguous)
  - `ranker.predict(model, features: pd.DataFrame) -> np.ndarray` (float64; uses the model's own feature names, float32 input)
  - `ranker.order_candidates(scores, lib, gate_tau: float, mass_error) -> np.ndarray` (indices, best first)
  - `ranker.save(model, path)`, `ranker.load(path, feature_names=FEATURES) -> Booster` (`FileNotFoundError` if missing, `ValueError` on a different feature list)

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pandas as pd
import pytest

from src import channel2, ranker, ranker_features

FEATURES = list(ranker_features.FEATURES)


def synthetic(n_groups=200, size=10, seed=0):
    """Groups where the truth has a clearly higher fp_raw; formula_score is pure noise; every other
    feature is constant 0, so a model trained here only ever splits on fp_raw / formula_score and
    behaves predictably on out-of-range inputs (the channel2 fixture in Task 4)."""
    rng = np.random.default_rng(seed)
    frames = []
    for g in range(n_groups):
        frame = pd.DataFrame(np.zeros((size, len(FEATURES)), dtype=np.float32), columns=FEATURES)
        label = np.zeros(size, dtype=np.int8)
        label[rng.integers(size)] = 1
        frame["fp_raw"] = (rng.normal(0, 5, size) + 10 * label).astype(np.float32)
        frame["formula_score"] = rng.normal(size=size).astype(np.float32)
        frame["label"] = label
        frame["group"] = g
        frame["molecule"] = f"m{g // 2}"
        frame["draw"] = g % 2
        frame["gated"] = False
        frame["mass_error_da"] = rng.uniform(0, 0.003, size)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def test_group_sizes():
    assert ranker.group_sizes(np.array([3, 3, 5, 5, 5, 1])).tolist() == [2, 3, 1]
    with pytest.raises(ValueError):
        ranker.group_sizes(np.array([1, 2, 1]))


def test_trained_ranker_puts_the_truth_first():
    train, test = synthetic(seed=0), synthetic(n_groups=50, seed=1)
    model = ranker.train(train, num_boost_round=50)
    scores = ranker.predict(model, test)
    top1 = [g.loc[g.index[np.argmax(scores[g.index])], "label"] for _, g in test.groupby("group")]
    assert np.mean(top1) > 0.9


def test_early_stopping_sets_best_iteration():
    model = ranker.train(synthetic(seed=0), valid=synthetic(n_groups=40, seed=2), num_boost_round=500,
                         early_stopping_rounds=10)
    assert 0 < model.best_iteration < 500


def test_order_candidates_equals_the_shipped_formula_order():
    rng = np.random.default_rng(3)
    for _ in range(50):
        n = int(rng.integers(1, 30))
        lib = np.where(rng.random(n) < 0.3, rng.uniform(0.5, 1.0, n), 0.0)
        formula = rng.normal(size=n)
        mass_error = rng.choice([0.0, 0.001, 0.002], n)
        shipped = np.where(lib >= 0.8, channel2.GATE_BONUS + lib, formula)
        expected = np.lexsort((mass_error, -shipped))
        assert ranker.order_candidates(formula, lib, 0.8, mass_error).tolist() == expected.tolist()


def test_order_candidates_all_gated_and_single():
    lib = np.array([0.85, 0.95, 0.9])
    assert ranker.order_candidates(np.array([9.0, 0.0, 5.0]), lib, 0.8, np.zeros(3)).tolist() == [1, 2, 0]
    assert ranker.order_candidates(np.array([1.0]), np.array([0.0]), 0.8, np.zeros(1)).tolist() == [0]


def test_save_load_round_trip(tmp_path):
    frame = synthetic(n_groups=60)
    model = ranker.train(frame, num_boost_round=20)
    path = tmp_path / "m" / "ranker.txt"
    ranker.save(model, path)
    loaded = ranker.load(path)
    assert np.allclose(ranker.predict(model, frame), ranker.predict(loaded, frame))


def test_load_rejects_missing_file_and_other_features(tmp_path):
    with pytest.raises(FileNotFoundError):
        ranker.load(tmp_path / "missing.txt")
    frame = synthetic(n_groups=60)
    model = ranker.train(frame, feature_names=FEATURES[:-1], num_boost_round=5)
    ranker.save(model, tmp_path / "old.txt")
    with pytest.raises(ValueError):
        ranker.load(tmp_path / "old.txt")
```

- [ ] **Step 2: Run to verify they fail**

Run: `& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" -m pytest tests/test_ranker.py -v`
Expected: FAIL with `ImportError: cannot import name 'ranker'`

- [ ] **Step 3: Implement `src/ranker.py`**

```python
"""Trained candidate ranker (sub-project C spec, Section 4.2): LightGBM lambdarank, one group
per (molecule, draw), saved as a text model file (portable across LightGBM versions, unlike a
pickled sklearn model). Ordering keeps the Channel 2 library gate: candidates with
lib >= gate_tau first by lib, then the rest by model score, ties by smaller mass error."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config
from src.ranker_features import FEATURES

PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [25],
    "num_leaves": 15,
    "min_data_in_leaf": 50,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "lambdarank_truncation_level": 25,
    "seed": config.RANDOM_STATE,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}


def group_sizes(group_ids) -> np.ndarray:
    ids = np.asarray(group_ids)
    if len(ids) == 0:
        return np.zeros(0, dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    if len(np.unique(ids)) != len(starts):
        raise ValueError("the rows of each group must be contiguous")
    return np.diff(np.r_[starts, len(ids)])


def _dataset(frame: pd.DataFrame, feature_names, reference=None) -> lgb.Dataset:
    return lgb.Dataset(
        frame[list(feature_names)].to_numpy(dtype=np.float32),
        label=frame["label"].to_numpy(),
        group=group_sizes(frame["group"].to_numpy()),
        feature_name=list(feature_names),
        reference=reference,
        free_raw_data=False,
    )


def train(frame: pd.DataFrame, feature_names=FEATURES, num_boost_round: int = 2000,
          valid: pd.DataFrame | None = None, early_stopping_rounds: int = 100) -> lgb.Booster:
    train_set = _dataset(frame, feature_names)
    kwargs = {}
    if valid is not None:
        kwargs["valid_sets"] = [_dataset(valid, feature_names, reference=train_set)]
        kwargs["callbacks"] = [lgb.early_stopping(early_stopping_rounds, verbose=False)]
    return lgb.train(PARAMS, train_set, num_boost_round=num_boost_round, **kwargs)


def predict(model: lgb.Booster, features: pd.DataFrame) -> np.ndarray:
    x = features[model.feature_name()].to_numpy(dtype=np.float32)
    best = model.best_iteration
    return np.asarray(model.predict(x, num_iteration=best if best and best > 0 else None), dtype=np.float64)


def order_candidates(scores, lib, gate_tau: float, mass_error) -> np.ndarray:
    lib = np.asarray(lib, dtype=np.float64)
    gated = lib >= gate_tau
    key = np.where(gated, lib, np.asarray(scores, dtype=np.float64))
    return np.lexsort((np.asarray(mass_error), -key, ~gated))


def save(model: lgb.Booster, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(path))


def load(path, feature_names=FEATURES) -> lgb.Booster:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    model = lgb.Booster(model_file=str(path))
    if model.feature_name() != list(feature_names):
        raise ValueError(f"{path} was trained on {model.feature_name()}, the code expects {list(feature_names)}")
    return model
```

- [ ] **Step 4: Run tests**

Run: `& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" -m pytest tests/test_ranker.py -v`
Expected: 7 PASS.

- [ ] **Step 5: Commit**

```powershell
git add src/ranker.py tests/test_ranker.py
git commit -m "ranker: LightGBM lambdarank train/predict/save/load and gate-preserving candidate order" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Model path in `channel2` and `submission`

**Files:**
- Modify: `src/channel2.py` (`rank_evidence`, `predict_channel2`)
- Modify: `src/submission.py` (`build_channel2_submission`)
- Test: `tests/test_channel2.py`, `tests/test_submission.py`

**Interfaces:**
- Consumes: `channel2.candidate_arrays`, `ranker_features.candidate_features`, `ranker.predict`, `ranker.order_candidates`, `ranker.load`.
- Produces: `channel2.rank_evidence(..., model=None, n_spectra: int = 1)`; `channel2.predict_channel2(..., model=None)`; `submission.build_channel2_submission(..., ranker_path: Path | None = None)`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_channel2.py`)

```python
def _fp_model():
    from src import ranker
    from tests.test_ranker import synthetic
    return ranker.train(synthetic(seed=0), num_boost_round=50)


def test_model_path_reorders_by_the_model_and_keeps_the_gate(tmp_path):
    pool, index, query = _setup(tmp_path)
    fp_packed = np.packbits(np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 1, 1]], np.uint8), axis=1)  # R, X, Y
    z = np.array([-5.0, 5.0, 5.0, 5.0], np.float32)  # Y's f.z = 15, X's = -5
    params = channel2.Channel2Params(w=1.0, gate_tau=0.5)
    evidence = channel2.gather_evidence(query, pool, index, params)
    model = _fp_model()  # learned: high fp_raw = truth
    formula = channel2.rank_evidence(evidence, pool, index, {}, params, z=z, fp_packed=fp_packed)
    assert formula[0] == "X"  # v = 0: analog evidence decides
    learned = channel2.rank_evidence(evidence, pool, index, {}, params, z=z, fp_packed=fp_packed, model=model, n_spectra=1)
    assert learned[0] == "Y" and set(learned) == set(formula)
    gated = channel2.rank_evidence(evidence, pool, index, {"X": 0.9}, params, z=z, fp_packed=fp_packed, model=model)
    assert gated[0] == "X"


def test_model_path_without_fpnet_logits_and_empty_molecule(tmp_path):
    pool, index, query = _setup(tmp_path)
    model = _fp_model()
    ranked = channel2.predict_channel2(query, pool, index, {}, channel2.Channel2Params(), model=model)
    assert set(ranked["m1"]) == {"X", "Y"}
    query.loc[0, "adduct"] = "[M+2H]2+"
    assert channel2.predict_channel2(query, pool, index, {}, channel2.Channel2Params(), model=model)["m1"] == []
```

And in `tests/test_submission.py` append:

```python
def test_channel2_submission_rejects_a_missing_ranker_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        submission.build_channel2_submission(tmp_path / "train.parquet", tmp_path / "test.parquet", tmp_path,
                                             ranker_path=tmp_path / "missing_ranker.txt")
```
(`tests/test_submission.py` already imports `pytest` and `from src import ... submission`. `tests/` is a package, so `from tests.test_ranker import synthetic` works in `test_channel2.py`.)

- [ ] **Step 2: Run to verify they fail**

Run: `& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" -m pytest tests/test_channel2.py tests/test_submission.py -k "model_path or missing_ranker" -v`
Expected: FAIL with `TypeError: ... unexpected keyword argument 'model'` / `'ranker_path'`.

- [ ] **Step 3: Implement in `src/channel2.py`**

Replace `rank_evidence` and `predict_channel2` with (the formula branch is today's code, unchanged):

```python
def rank_evidence(
    evidence: MoleculeEvidence,
    pool: CandidatePool,
    index: AnalogIndex,
    lib_hits: dict,
    params: Channel2Params,
    exclude: frozenset = frozenset(),
    z=None,
    fp_packed=None,
    model=None,
    n_spectra: int = 1,
) -> list[str]:
    """Without `model`: the shipped formula (unchanged). With a trained ranker (sub-project C):
    gated candidates first by library score, the rest by the model, ties by mass error."""
    if model is not None:
        from src import ranker, ranker_features  # lightgbm only on the model path

        arrays = candidate_arrays(evidence, pool, index, lib_hits, params, exclude, z, fp_packed)
        if len(arrays.keys) == 0:
            return []
        feats = ranker_features.candidate_features(arrays, evidence.target_mass, n_spectra, params)
        order = ranker.order_candidates(ranker.predict(model, feats), arrays.lib, params.gate_tau, arrays.mass_error)
        return arrays.keys[order].tolist()
    cand = _candidates(evidence, pool, exclude, lib_hits)
    if len(cand) == 0:
        return []
    keys = pool.inchikey14[cand]
    rows, sims = _restrict_analogs(evidence, index, params)
    analog = analog_scores(pool.fingerprints[cand], index.fingerprints[rows], sims, params.sim_power)
    lib = np.array([lib_hits.get(key, 0.0) for key in keys])
    fp = fp_candidate_scores(cand, z, fp_packed)
    score = combined_score(lib, analog, params, None if fp is None else standardize(fp))
    mass_error = np.abs(pool.neutral_mass[cand] - evidence.target_mass)
    return keys[np.lexsort((mass_error, -score))].tolist()
```

```python
def predict_channel2(
    query_df: pd.DataFrame,
    pool: CandidatePool,
    index: AnalogIndex,
    lib_predictions: dict,
    params: Channel2Params,
    exclude: frozenset = frozenset(),
    fp_logits: dict | None = None,
    fp_packed=None,
    model=None,
) -> dict[str, list[str]]:
    ranked = {}
    for molecule_id, molecule_rows in query_df.groupby("molecule_id", sort=False):
        evidence = gather_evidence(molecule_rows, pool, index, params)
        lib_hits = dict(lib_predictions.get(molecule_id, []))
        ranked[molecule_id] = rank_evidence(
            evidence, pool, index, lib_hits, params, exclude, z=(fp_logits or {}).get(molecule_id),
            fp_packed=fp_packed, model=model, n_spectra=len(molecule_rows),
        )
    return ranked
```

- [ ] **Step 4: Implement in `src/submission.py`**

Add `ranker_path: Path | None = None` as the last parameter of `build_channel2_submission`, extend its docstring with: "`ranker_path`: a trained ranker (sub-project C) orders the ungated candidates instead of the formula; a given path that does not exist is an error, never a silent fall-back to the formula." Then, as the **first** statements after `params = params or channel2.SHIPPED_PARAMS`:

```python
    model = None
    if ranker_path is not None:
        from src import ranker  # lightgbm only when a ranker is shipped

        model = ranker.load(ranker_path)
        log(f"ranker: {Path(ranker_path).name}, {model.num_trees()} trees")
```
and change the `predict_channel2` call to pass `model=model`:
```python
    ranked = channel2.predict_channel2(test_df, pool, index, lib_predictions, params, fp_logits=fp_logits,
                                       fp_packed=fp_packed, model=model)
```

- [ ] **Step 5: Run the whole suite**

Run: `& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" -m pytest -q`
Expected: all pass (the existing `test_channel2.py` tests pin the unchanged formula path).

- [ ] **Step 6: Commit**

```powershell
git add src/channel2.py src/submission.py tests/test_channel2.py tests/test_submission.py
git commit -m "Channel 2 and submission: optional trained ranker for the ungated candidates (formula path unchanged)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: `src/ranker_eval.py` (folds, per-group RR, OOF CV, paired delta)

**Files:**
- Create: `src/ranker_eval.py`
- Test: `tests/test_ranker_eval.py`

**Interfaces:**
- Consumes: `ranker.train`, `ranker.predict`, `ranker.order_candidates`, `evaluate.paired_bootstrap_ci`, `config.TOPN`.
- Frame contract (rows = candidates, groups contiguous): `FEATURES` + `label` (int8), `group` (int), `molecule` (str), `draw` (int), `gated` (bool), `mass_error_da` (float). Groups table: `group`, `cohort`, `molecule`, `draw`, `truth_in_candidates` (bool), `formula_rr` (float), `n_candidates` (int) — one row per (molecule, draw) including groups whose truth is not a candidate (those have no rows in the frame).
- Produces:
  - `assign_folds(molecules, n_splits=5, seed=config.RANDOM_STATE) -> dict[str, int]`
  - `group_rr(frame, scores, gate_tau, k=config.TOPN) -> pd.Series` (index = group)
  - `molecule_rr(groups, rr_by_group: pd.Series) -> pd.Series` (index = molecule; mean over draws; groups missing from `rr_by_group` count 0)
  - `cross_validate(frame, groups, folds, extra_molecules=frozenset(), fraction=1.0, feature_names=FEATURES, gate_tau=0.8, seed=config.RANDOM_STATE) -> tuple[pd.Series, list[int]]` (OOF molecule RR over the molecules in `folds`; best iterations)
  - `paired_delta(a: pd.Series, b: pd.Series) -> dict` (`mean`, `ci_low`, `ci_high`, `n`)

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pandas as pd

from src import ranker_eval
from tests.test_ranker import synthetic


def _groups(frame):
    g = frame.groupby("group").agg(molecule=("molecule", "first"), draw=("draw", "first")).reset_index()
    g["cohort"] = "tuning"
    g["truth_in_candidates"] = True
    g["formula_rr"] = 0.0
    g["n_candidates"] = 10
    return g


def test_assign_folds_is_balanced_and_deterministic():
    mols = [f"m{i}" for i in range(23)] * 2
    a, b = ranker_eval.assign_folds(mols), ranker_eval.assign_folds(mols)
    assert a == b and set(a) == set(mols)
    sizes = np.bincount(list(a.values()))
    assert sizes.max() - sizes.min() <= 1


def test_group_rr_with_gate_and_top_k():
    frame = pd.DataFrame({
        "group": [0, 0, 0, 1, 1],
        "label": [0, 1, 0, 1, 0],
        "lib": [0.9, 0.0, 0.0, 0.0, 0.0],
        "mass_error_da": [0.0, 0.0, 0.0, 0.0, 0.0],
    })
    scores = np.array([-1.0, 5.0, 1.0, 0.0, 3.0])
    rr = ranker_eval.group_rr(frame, scores, gate_tau=0.8)
    assert rr[0] == 0.5  # gated row 0 first, truth second
    assert rr[1] == 0.5
    assert ranker_eval.group_rr(frame, scores, gate_tau=0.8, k=1)[0] == 0.0


def test_molecule_rr_counts_missing_groups_as_zero():
    groups = pd.DataFrame({"group": [0, 1, 2], "molecule": ["a", "a", "b"], "truth_in_candidates": [True, False, True]})
    out = ranker_eval.molecule_rr(groups, pd.Series({0: 1.0, 2: 0.5}))
    assert out["a"] == 0.5 and out["b"] == 0.5


def test_cross_validate_beats_a_noise_formula():
    frame = synthetic(n_groups=200)
    groups = _groups(frame)
    folds = ranker_eval.assign_folds(groups["molecule"])
    oof, iters = ranker_eval.cross_validate(frame, groups, folds, gate_tau=0.8)
    assert set(oof.index) == set(folds) and len(iters) == 5
    formula = ranker_eval.molecule_rr(groups, ranker_eval.group_rr(frame, frame["formula_score"].to_numpy(), 0.8))
    assert oof.mean() > formula.mean() + 0.3


def test_cross_validate_extra_molecules_train_but_are_not_scored():
    frame = synthetic(n_groups=240)
    groups = _groups(frame)
    clean = groups[groups.molecule.map(lambda m: int(m[1:]) < 100)]
    folds = ranker_eval.assign_folds(clean["molecule"])
    extra = set(groups["molecule"]) - set(folds)
    oof, _ = ranker_eval.cross_validate(frame, clean, folds, extra_molecules=extra, gate_tau=0.8)
    assert set(oof.index) == set(folds)
    half, _ = ranker_eval.cross_validate(frame, clean, folds, fraction=0.5, gate_tau=0.8)
    assert set(half.index) == set(folds)


def test_paired_delta():
    a = pd.Series({"x": 1.0, "y": 0.5, "z": 0.5})
    b = pd.Series({"x": 0.5, "y": 0.5, "z": 0.0})
    out = ranker_eval.paired_delta(a, b)
    assert np.isclose(out["mean"], 1 / 3) and out["n"] == 3 and out["ci_low"] <= out["mean"] <= out["ci_high"]
```

- [ ] **Step 2: Run to verify they fail**

Run: `& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" -m pytest tests/test_ranker_eval.py -v`
Expected: FAIL with `ImportError: cannot import name 'ranker_eval'`

- [ ] **Step 3: Implement `src/ranker_eval.py`**

```python
"""Evaluation helpers for the trained ranker (sub-project C spec, Section 5): molecule folds,
RR@25 per (molecule, draw) group under the gate-preserving order, out-of-fold cross-validation
and paired bootstrap deltas. Molecule sets are Python sets / pandas `isin`, never `np.isin` on
object arrays (README Task 9 incident)."""
import numpy as np
import pandas as pd

from src import config, evaluate, ranker
from src.ranker_features import FEATURES


def assign_folds(molecules, n_splits: int = 5, seed: int = config.RANDOM_STATE) -> dict:
    keys = sorted(set(molecules))
    order = np.random.default_rng(seed).permutation(len(keys))
    return {keys[i]: j % n_splits for j, i in enumerate(order)}


def _group_slices(group_ids: np.ndarray):
    sizes = ranker.group_sizes(group_ids)
    start = 0
    for size in sizes:
        yield group_ids[start], slice(start, start + size)
        start += size


def group_rr(frame: pd.DataFrame, scores, gate_tau: float, k: int = config.TOPN) -> pd.Series:
    scores = np.asarray(scores, dtype=np.float64)
    lib = frame["lib"].to_numpy(dtype=np.float64)
    mass_error = frame["mass_error_da"].to_numpy(dtype=np.float64)
    label = frame["label"].to_numpy()
    out = {}
    for group, part in _group_slices(frame["group"].to_numpy()):
        order = ranker.order_candidates(scores[part], lib[part], gate_tau, mass_error[part])
        hit = np.flatnonzero(label[part][order] == 1)
        out[group] = 1.0 / (hit[0] + 1) if len(hit) and hit[0] < k else 0.0
    return pd.Series(out, dtype=np.float64)


def molecule_rr(groups: pd.DataFrame, rr_by_group: pd.Series) -> pd.Series:
    rr = groups["group"].map(rr_by_group).fillna(0.0).to_numpy()
    return pd.Series(rr, index=groups["molecule"].to_numpy()).groupby(level=0).mean()


def cross_validate(frame: pd.DataFrame, groups: pd.DataFrame, folds: dict, extra_molecules=frozenset(),
                   fraction: float = 1.0, feature_names=FEATURES, gate_tau: float = 0.8,
                   seed: int = config.RANDOM_STATE) -> tuple[pd.Series, list[int]]:
    """Fold k is scored by a model trained on the folds other than k and k+1 (plus
    `extra_molecules`, never scored), early-stopped on fold k+1. `fraction` < 1 subsamples the
    training molecules (learning curve). Gated rows never enter training."""
    n_splits = max(folds.values()) + 1
    row_fold = frame["molecule"].map(folds)
    trainable = ~frame["gated"].to_numpy(dtype=bool)
    rng = np.random.default_rng(seed)
    parts, iterations = [], []
    for k in range(n_splits):
        v = (k + 1) % n_splits
        train_mols = sorted({m for m, f in folds.items() if f not in (k, v)} | set(extra_molecules))
        if fraction < 1.0:
            size = max(1, int(round(fraction * len(train_mols))))
            train_mols = rng.choice(np.array(train_mols, dtype=object), size=size, replace=False).tolist()
        in_train = frame["molecule"].isin(set(train_mols)).to_numpy() & trainable
        in_valid = (row_fold == v).to_numpy() & trainable
        model = ranker.train(frame[in_train], feature_names, valid=frame[in_valid])
        iterations.append(int(model.best_iteration))
        test = frame[(row_fold == k).to_numpy()]
        parts.append(group_rr(test, ranker.predict(model, test), gate_tau))
    scored = groups[groups["molecule"].isin(set(folds))]
    return molecule_rr(scored, pd.concat(parts)), iterations


def paired_delta(a: pd.Series, b: pd.Series) -> dict:
    diff = (a - b.reindex(a.index)).to_numpy()
    low, high = evaluate.paired_bootstrap_ci(diff, random_state=config.RANDOM_STATE)
    return {"mean": float(diff.mean()), "ci_low": float(low), "ci_high": float(high), "n": int(len(diff))}
```

- [ ] **Step 4: Run tests**

Run: `& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" -m pytest tests/test_ranker_eval.py -v`
Expected: 6 PASS.

- [ ] **Step 5: Commit**

```powershell
git add src/ranker_eval.py tests/test_ranker_eval.py
git commit -m "ranker_eval: folds, per-group RR under the gate, OOF cross-validation, paired deltas" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Training-table builder (`src/ranker_data.py` + `scripts/build_ranker_dataset.py`)

**Files:**
- Create: `src/ranker_data.py`
- Create: `scripts/build_ranker_dataset.py`
- Test: `tests/test_ranker_data.py`

**Interfaces:**
- Consumes: `channel2.gather_evidence`, `channel2.candidate_arrays`, `channel2.SHIPPED_PARAMS`, `class2eval.{TUNING_LIBS, REPORT_B_LIBS, REPORT_LIB, sample_query_rows, pool_exclusions, check_no_leaks, prepare_molecules, channel2_rr}`, `ranker_features.candidate_features`, `fpnet.{load_checkpoint, check_compatible, molecule_logits}`, `candidates.{build_reference_library, reachable_row_mask}`, `channel1.predict_channel1`, `analogs.{representative_rows, build_analog_index}`, `data.{load_metadata, load_rows_by_position}`, `fpnet_data.{load_cohorts, assert_no_leak}`, `pool.{load_pool, load_fpnet_fingerprints}`.
- Produces (read by Task 7): `data/processed/ranker/{tuning,report_b,report_a,internal_val_np}.parquet` (frame contract of Task 5), `data/processed/ranker/groups.parquet` (groups contract of Task 5), `data/processed/ranker/build.json`. Helpers: `ranker_data.QUERY_LIBS`, `ranker_data.internal_val_np(meta, internal_val, pool) -> list[str]`, `ranker_data.mass_chunks(masses: dict, size: int) -> list[list[str]]`, `ranker_data.molecule_frame(arrays, truth, target_mass, n_spectra, params) -> pd.DataFrame | None`.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np
import pandas as pd

from src import channel2, class2eval, ranker_data, ranker_features
from src import pool as pool_mod
from src.channel2 import CandidateArrays


def test_query_libs_per_cohort():
    assert ranker_data.QUERY_LIBS == {
        "tuning": class2eval.TUNING_LIBS,
        "internal_val_np": class2eval.TUNING_LIBS,
        "report_b": class2eval.REPORT_B_LIBS,
        "report_a": (class2eval.REPORT_LIB,),
    }


def test_internal_val_np_keeps_coconut_structures_with_a_natural_product_spectrum(tmp_path):
    frame = pd.DataFrame({"inchikey14": ["A", "B", "C", "D"], "smiles": ["A", "B", "C", "D"],
                          "neutral_mass": [1.0, 2.0, 3.0, 4.0], "source": ["coconut", "coconut", "train", "coconut"]})
    pool_mod.save_pool(frame, np.zeros((4, pool_mod.FP_BYTES), np.uint8), tmp_path)
    pool = pool_mod.load_pool(tmp_path)
    meta = pd.DataFrame({"inchikey14": ["A", "A", "B", "C", "D", "E"],
                         "ingest_lib": ["enveda-180", "riken", "enveda-180", "riken", "gnps", "riken"]})
    # A: coconut + riken -> in; B: only enveda-180 -> out; C: train-only pool source -> out;
    # D: coconut + gnps -> in; E: not in internal_val -> out
    assert ranker_data.internal_val_np(meta, ["A", "B", "C", "D"], pool) == ["A", "D"]


def test_mass_chunks_sorted_and_sized():
    masses = {"a": 300.0, "b": 100.0, "c": 200.0, "d": np.nan, "e": 150.0}
    assert ranker_data.mass_chunks(masses, 2) == [["b", "e"], ["c", "a"], ["d"]]


def test_molecule_frame():
    arrays = CandidateArrays(np.array(["A", "B"], dtype=object), np.array([0.9, 0.0]), np.zeros((2, 0)),
                             np.zeros(0), None, np.array([0.001, 0.0]))
    params = channel2.Channel2Params(gate_tau=0.8)
    assert ranker_data.molecule_frame(arrays, "Z", 300.0, 2, params) is None
    out = ranker_data.molecule_frame(arrays, "B", 300.0, 2, params)
    assert out["label"].tolist() == [0, 1] and out["gated"].tolist() == [True, False]
    assert out["mass_error_da"].tolist() == [0.001, 0.0]
    assert list(out.columns[:16]) == list(ranker_features.FEATURES)
```

- [ ] **Step 2: Run to verify they fail**

Run: `& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" -m pytest tests/test_ranker_data.py -v`
Expected: FAIL with `ImportError: cannot import name 'ranker_data'`

- [ ] **Step 3: Implement `src/ranker_data.py`**

```python
"""Pieces of the ranker training-table build (sub-project C spec, Section 4.3) that are pure
enough to unit-test; the I/O loop is `scripts/build_ranker_dataset.py`."""
import numpy as np
import pandas as pd

from src import class2eval, ranker_features

QUERY_LIBS = {
    "tuning": class2eval.TUNING_LIBS,
    "internal_val_np": class2eval.TUNING_LIBS,
    "report_b": class2eval.REPORT_B_LIBS,
    "report_a": (class2eval.REPORT_LIB,),
}


def internal_val_np(meta: pd.DataFrame, internal_val, pool) -> list[str]:
    """`internal_val` structures in the pool as COCONUT with at least one spectrum in a
    natural-product library (`TUNING_LIBS`); enveda-180-only (drug-like) structures drop out."""
    wanted = set(internal_val)
    np_keys = set(meta.loc[meta["ingest_lib"].isin(class2eval.TUNING_LIBS), "inchikey14"])
    keep = []
    for key in sorted(wanted & np_keys):
        row = pool.row_of.get(key)
        if row is not None and pool.source[row] == "coconut":
            keep.append(key)
    return keep


def mass_chunks(masses: dict, size: int) -> list[list[str]]:
    """Molecules sorted by neutral mass (NaN last) in chunks of `size`, so each chunk's reference
    library only holds rows reachable from a narrow mass range."""
    keys = sorted(masses, key=lambda k: (np.isnan(masses[k]), masses[k] if not np.isnan(masses[k]) else 0.0))
    return [keys[i:i + size] for i in range(0, len(keys), size)]


def molecule_frame(arrays, truth: str, target_mass: float, n_spectra: int, params) -> pd.DataFrame | None:
    """Feature rows of one (molecule, draw) plus `label`, `gated`, `mass_error_da`; None when the
    truth is not a candidate (the group then only appears in groups.parquet, RR 0)."""
    hit = arrays.keys == truth
    if not hit.any():
        return None
    out = ranker_features.candidate_features(arrays, target_mass, n_spectra, params)
    out["label"] = hit.astype(np.int8)
    out["gated"] = arrays.lib >= params.gate_tau
    out["mass_error_da"] = arrays.mass_error
    return out
```

- [ ] **Step 4: Run tests**

Run: `& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" -m pytest tests/test_ranker_data.py -v`
Expected: 4 PASS.

- [ ] **Step 5: Write `scripts/build_ranker_dataset.py`**

```python
"""Builds the ranker training/evaluation table (sub-project C spec, Section 4.3). Run by the user:

    python scripts/build_ranker_dataset.py                      # real run
    python scripts/build_ranker_dataset.py --train <reduced.parquet> --limit 30 --out <scratch dir>   # smoke

One reference library/analog index without any spectrum of the held-out set H (Class-2
condition for all cohorts at once); FPNet R1+R2 logits (single + merged views averaged, as the
shipped kernel) on CPU; 5 test-like query draws; features via channel2.candidate_arrays +
ranker_features (the submission's own path); `formula_rr` from the independent
class2eval.channel2_rr, the notebook-06 control."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import (analogs, candidates, channel1, channel2, class2eval, config, data, features, fpnet,  # noqa: E402
                 fpnet_data, ranker_data)
from src import pool as pool_mod  # noqa: E402

SPEC_COLS = ["inchikey14", "precursor_mz", "adduct", "instrument_type", "ionization_mode", "collision_energy_ev",
             "ms2_mzs", "ms2_normalized_intensities"]
VIEWS = [(ROOT / "models/fpnet/s_ctr_aug/best.pt", "single"), (ROOT / "models/fpnet/m_ctr_aug/best.pt", "merged")]
COHORT_ORDER = ("tuning", "report_b", "report_a", "internal_val_np")


def molecule_z(models, q):
    per_view = [fpnet.molecule_logits(model, q, view) for model, view in models]
    out = {}
    for key in per_view[0]:
        found = [v[key] for v in per_view if v.get(key) is not None]
        out[key] = np.mean(found, axis=0) if found else None
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=config.TRAIN_PARQUET)
    parser.add_argument("--out", type=Path, default=config.DATA_PROCESSED_DIR / "ranker")
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--chunk", type=int, default=400)
    parser.add_argument("--limit", type=int, default=None, help="molecules per cohort (smoke test only)")
    args = parser.parse_args(argv)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)  # noqa: E731
    args.out.mkdir(parents=True, exist_ok=True)
    params = channel2.SHIPPED_PARAMS

    cohorts = fpnet_data.load_cohorts()
    meta = data.load_metadata(args.train)
    present = set(meta["inchikey14"])
    pool = pool_mod.load_pool()
    fp_packed = pool_mod.load_fpnet_fingerprints(name=pool_mod.FPNET_FP_FILE)
    models = []
    for path, view in VIEWS:
        model, _bits = fpnet.load_checkpoint(path, "cpu")  # CPU = the submission kernel's device
        fpnet.check_compatible(model, fp_packed)
        models.append((model, view))
    sets = {name: [k for k in cohorts[name] if k in present] for name in ("tuning", "report_b", "report_a")}
    sets["internal_val_np"] = ranker_data.internal_val_np(meta, cohorts["internal_val"], pool)
    if args.limit:
        sets = {name: keys[:args.limit] for name, keys in sets.items()}
    fpnet_data.assert_no_leak(set(cohorts["train"]), sets)  # FPNet never trained on any of them
    held = set().union(*map(set, sets.values()))
    log({name: len(keys) for name, keys in sets.items()})

    ref_meta = meta.loc[~meta["inchikey14"].isin(held)]
    rep_df = data.load_rows_by_position(args.train, analogs.representative_rows(ref_meta), columns=SPEC_COLS)
    index = analogs.build_analog_index(rep_df, pool)
    del rep_df
    assert not any(key in held for key in index.inchikey14), "held-out structure in the analog index"
    ref_mass = features.neutral_mass(ref_meta["precursor_mz"].to_numpy(), ref_meta["adduct"].to_numpy())
    ok = ~np.isnan(ref_mass)
    ref_order = np.argsort(ref_mass[ok], kind="stable")
    ref_labels, ref_sorted = ref_meta.index[ok][ref_order], ref_mass[ok][ref_order]
    exclude = class2eval.pool_exclusions(held, pool)
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
    log(f"analog index {len(index.inchikey14):,}; reference rows {len(ref_labels):,}")

    group_rows, next_group, realized = [], 0, {}
    for cohort in COHORT_ORDER:
        keys = set(sets[cohort])
        query_pool = meta.index[meta["inchikey14"].isin(keys) & meta["ingest_lib"].isin(ranker_data.QUERY_LIBS[cohort])]
        draw_rows = [class2eval.sample_query_rows(meta, query_pool, counts, seed=d) for d in range(args.draws)]
        qm = meta.loc[query_pool]
        masses = pd.Series(features.neutral_mass(qm["precursor_mz"].to_numpy(), qm["adduct"].to_numpy()),
                           index=qm["inchikey14"].to_numpy()).groupby(level=0).median().to_dict()
        frames, spectra = [], []
        for chunk in ranker_data.mass_chunks(masses, args.chunk):
            chunk_set = set(chunk)
            rows_d = [r[meta.loc[r, "inchikey14"].isin(chunk_set).to_numpy()] for r in draw_rows]
            all_rows = pd.Index(np.unique(np.concatenate([r.to_numpy() for r in rows_d])))
            if len(all_rows) == 0:
                continue
            qdf = data.load_rows_by_position(args.train, all_rows, columns=SPEC_COLS)
            qdf["molecule_id"] = qdf["inchikey14"]
            qmass = features.neutral_mass(qdf["precursor_mz"].to_numpy(), qdf["adduct"].to_numpy())
            lib_rows = ref_labels[candidates.reachable_row_mask(ref_sorted, qmass, 8.5)]
            library = candidates.build_reference_library(
                data.load_rows_by_position(args.train, lib_rows, columns=SPEC_COLS), entropy_weight=True)
            for d, rows in enumerate(rows_d):
                q = qdf.loc[rows]
                lib_pred = channel1.predict_channel1(q, library, ppm_window=8.5, entropy_weight=True)
                leaks = class2eval.check_no_leaks(lib_pred, index, held)
                assert not leaks["lib_leaks"] and not leaks["analog_leaks"], leaks
                z = molecule_z(models, q)
                for mid, g in q.groupby("molecule_id", sort=True):
                    spectra.append(len(g))
                    ev = channel2.gather_evidence(g, pool, index, params)
                    arrays = channel2.candidate_arrays(ev, pool, index, dict(lib_pred.get(mid, [])), params,
                                                       exclude, z.get(mid), fp_packed)
                    prep = class2eval.prepare_molecules({mid: ev}, lib_pred, pool, index, exclude, z, fp_packed)
                    formula_rr = float(class2eval.channel2_rr(prep, params)[0])
                    frame = ranker_data.molecule_frame(arrays, mid, ev.target_mass, len(g), params)
                    if frame is not None:
                        assert not frame.loc[frame["label"] == 1, "gated"].any(), f"gated truth {mid}"
                        frame["group"], frame["molecule"], frame["draw"] = next_group, mid, d
                        frames.append(frame)
                    group_rows.append({"group": next_group, "cohort": cohort, "molecule": mid, "draw": d,
                                       "truth_in_candidates": frame is not None, "formula_rr": formula_rr,
                                       "n_candidates": len(arrays.keys)})
                    next_group += 1
            del library, qdf
            log(f"{cohort}: {len(chunk)} molecules done, {next_group:,} groups so far")
        table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        table.to_parquet(args.out / f"{cohort}.parquet", index=False)
        realized[cohort] = float(np.mean(spectra)) if spectra else 0.0
        log(f"{cohort}: {len(table):,} candidate rows; realized spectra/molecule {realized[cohort]:.2f}")
    groups = pd.DataFrame(group_rows)
    groups.to_parquet(args.out / "groups.parquet", index=False)
    build = {"params": str(params), "views": [str(p) for p, _ in VIEWS], "draws": args.draws, "limit": args.limit,
             "molecules": {k: len(v) for k, v in sets.items()}, "held_out": len(held),
             "reference_rows": int(len(ref_labels)), "realized_spectra_per_molecule": realized,
             "test_spectra_per_molecule": float(counts.mean()),
             "recall": groups.groupby("cohort")["truth_in_candidates"].mean().round(4).to_dict(),
             "seconds": round(time.time() - t0)}
    (args.out / "build.json").write_text(json.dumps(build, indent=1))
    log(build)


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Build a reduced smoke-test parquet in the scratchpad (never the full spectra)**

Write this to `<scratchpad>/make_ranker_sample.py` and run it with the env python. It keeps every row of the first 30 molecules of each cohort, **the worst hub molecule** (most rows in train), and 3,000 random other structures, read by position (`load_rows_by_position`), never the whole file:

```python
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, r"C:\Users\alher\Desktop\Enveda_CASMI")
from src import config, data, fpnet_data, ranker_data
from src import pool as pool_mod

OUT = Path(sys.argv[1])
meta = data.load_metadata(config.TRAIN_PARQUET)
cohorts = fpnet_data.load_cohorts()
pool = pool_mod.load_pool()
keep = set()
for name in ("tuning", "report_b", "report_a"):
    keep |= set(cohorts[name][:30])
keep |= set(ranker_data.internal_val_np(meta, cohorts["internal_val"], pool)[:30])
hub = meta.groupby("inchikey14").size().idxmax()
keep.add(hub)
others = sorted(set(meta["inchikey14"]) - keep)
rng = np.random.default_rng(0)
keep |= set(rng.choice(np.array(others, dtype=object), size=3000, replace=False).tolist())
positions = meta.index[meta["inchikey14"].isin(keep)]
rows = data.load_rows_by_position(config.TRAIN_PARQUET, positions)
rows.reset_index(drop=True).to_parquet(OUT, index=False)
print(f"hub {hub}: {int((meta.inchikey14 == hub).sum())} rows; sample {len(rows):,} rows, {len(keep):,} structures")
```

Run:
```powershell
& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" <scratchpad>\make_ranker_sample.py <scratchpad>\ranker_sample.parquet
```
Expected: prints the hub (≥1,000 rows) and a sample of roughly 100-200k rows.

- [ ] **Step 7: Smoke-run the builder on the sample**

```powershell
& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" scripts/build_ranker_dataset.py --train <scratchpad>\ranker_sample.parquet --limit 30 --out <scratchpad>\ranker_smoke
```
Expected: finishes without assertion errors; `build.json` shows 4 cohorts with ≤30 molecules each, recall ≥ 0.9 per cohort, realized spectra/molecule between 2 and 3.1. Then check the control on the smoke output:

```powershell
& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" -c "import pandas as pd, numpy as np; from src import ranker_eval; d=r'<scratchpad>\ranker_smoke'; g=pd.read_parquet(d+'/groups.parquet'); f=pd.read_parquet(d+'/tuning.parquet'); rr=ranker_eval.group_rr(f, f['formula_score'].to_numpy(), 0.8); print(np.abs(rr.to_numpy()-g.set_index('group').loc[rr.index,'formula_rr'].to_numpy()).max())"
```
Expected: `0.0`. If not, stop and debug (the feature path and the independent `class2eval` path disagree).

Record the smoke run's seconds per molecule-draw and extrapolate to the real sizes (tuning 1,500 + report_b 500 + report_a 250 + internal_val_np from the log) × 5 draws; tell the user the estimate before they launch the real run. If it exceeds ~3 h, reduce `--chunk` overhead or propose running FPNet on the local GPU (note the fp16 vs CPU-fp32 difference) — ask the user.

- [ ] **Step 8: Run the full suite and commit**

Run: `& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" -m pytest -q` — expected all pass.

```powershell
git add src/ranker_data.py tests/test_ranker_data.py scripts/build_ranker_dataset.py
git commit -m "Ranker training-table builder: Class-2 condition for all held-out cohorts, R1+R2 logits, 5 test-like draws, formula_rr control" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

- [ ] **Step 9: USER runs the real build**

Ask the user to close any Jupyter kernel holding train data, then run:
```powershell
& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" scripts/build_ranker_dataset.py
```
and paste the final `build.json` log line. Do not start Task 7's findings until it exists.

---

### Task 7: Notebook 06 (validation steps 1a, 1b, 2, 3, 4)

**Files:**
- Create: `scripts/build_notebook06.py` (writes `notebooks/06_ranker.ipynb`, same pattern as `scripts/build_notebook05.py`)
- Create (by the user's run): `models/ranker/ranker_r1r2.txt`, `models/ranker/ranker_check.parquet`

**Interfaces:**
- Consumes: Task 6 outputs; `ranker`, `ranker_eval`, `ranker_features`, `channel2.SHIPPED_PARAMS`.
- Produces: the final model file + a 200-row feature sample with expected scores (Task 8's Kaggle self-check).

- [ ] **Step 1: Write `scripts/build_notebook06.py`**

```python
"""Writes notebooks/06_ranker.ipynb (sub-project C plan, Task 7). Kept as a script so the code
cells are reviewable as plain Python; findings are filled in the notebook itself."""
import json
from pathlib import Path

CELLS = []


def md(text):
    CELLS.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    CELLS.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")})


def findings():
    md("**Qué hallazgo hemos encontrado:** _(pendiente de ejecución)_\n\n**Qué significa para el proyecto:** _(pendiente)_")


md(r"""
# 06 — Ranker entrenado (sub-proyecto C)

Hoy el orden de los candidatos que no pasan la compuerta de librería (similitud < 0.8) sale de una **suma a mano**:
`librería + 16·primos + 4·FPNet`. Aquí entrenamos un modelo (LightGBM, objetivo de ranking) que aprende a combinar
esas señales, con moléculas que FPNet **no vio** al entrenar. Spec: `docs/superpowers/specs/2026-09-28-subproject-c-ranker-design.md`.

**En sencillo:** en vez de fijar nosotros cuánto vale cada pista, dejamos que un modelo lo aprenda de ejemplos
donde sabemos la respuesta. El banco local solo **filtra** (no enviamos si pierde claramente); quien decide es el
leaderboard (política de validación del README).
""")

md(r"""
## 1. Preparación

**Qué analizamos:** la tabla construida por `scripts/build_ranker_dataset.py`: una fila por candidato, un grupo por
(molécula, sorteo). Cohortes: ajuste (1.500) y B (500) = limpias; A (250) = solo filtro final; `internal_val_np` =
casi limpias (eligieron el checkpoint de FPNet).

**Qué hallazgo buscamos:** tamaños esperados, recall (verdad entre los candidatos) ~97% y espectros por molécula
cercanos al 3.03 del test.
""")

code(r"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src import channel2, config, ranker, ranker_eval, ranker_features

DIR = config.DATA_PROCESSED_DIR / "ranker"
TAU = channel2.SHIPPED_PARAMS.gate_tau
COLS = [*ranker_features.FEATURES, "label", "group", "molecule", "draw", "gated", "mass_error_da"]
groups = pd.read_parquet(DIR / "groups.parquet")
table = {c: pd.read_parquet(DIR / f"{c}.parquet", columns=COLS) for c in ("tuning", "report_b", "report_a", "internal_val_np")}
print(json.loads((DIR / "build.json").read_text()))
print(groups.groupby("cohort").agg(moleculas=("molecule", "nunique"), grupos=("group", "size"),
                                   recall=("truth_in_candidates", "mean"), formula_rr=("formula_rr", "mean"),
                                   candidatos_mediana=("n_candidates", "median")).round(4).to_string())
print({c: f"{len(f):,} filas" for c, f in table.items()})
""")
findings()

md(r"""
## 2. Control de fontanería (obligatorio)

**Qué analizamos:** puntuamos cada grupo con la columna `formula_score` usando el camino de evaluación del ranker
(`order_candidates` + `group_rr`) y lo comparamos con el RR que calculó, al construir la tabla, el código
**independiente** del banco actual (`class2eval.channel2_rr`).

**Qué hallazgo buscamos (escrito antes):** diferencia máxima **0** en todas las cohortes. Si no es 0, **paramos**: las
variables o el orden no son los del envío de 0.317 y nada de lo que sigue sería fiable.
""")

code(r"""
worst = {}
for c, frame in table.items():
    rr = ranker_eval.group_rr(frame, frame["formula_score"].to_numpy(), TAU)
    ref = groups.set_index("group").loc[rr.index, "formula_rr"].to_numpy()
    worst[c] = float(np.abs(rr.to_numpy() - ref).max())
print(worst)
assert max(worst.values()) < 1e-12, "control fallido: parar"
""")
findings()

md(r"""
## 3. Paso 1a — Validación cruzada en las cohortes limpias (ajuste + B)

**Qué analizamos:** 5 particiones por molécula (sus 5 sorteos juntos). Cada partición se puntúa con un modelo
entrenado en las otras (menos una, usada para parar a tiempo). Comparamos el RR@25 por molécula del ranker con el de
la fórmula enviada, sobre los mismos candidatos.

**Qué hallazgo buscamos (escrito antes):** IC 95% bootstrap pareado de (ranker − fórmula). **IC entero < 0 → no se
envía.** Cualquier otro resultado sigue adelante (el tamaño lo decide el leaderboard, no este banco).
""")

code(r"""
clean = pd.concat([table["tuning"], table["report_b"]], ignore_index=True)
clean_groups = groups[groups["cohort"].isin(["tuning", "report_b"])]
folds = ranker_eval.assign_folds(clean_groups["molecule"])
formula_clean = ranker_eval.molecule_rr(clean_groups, clean_groups.set_index("group")["formula_rr"])
oof, iters = ranker_eval.cross_validate(clean, clean_groups, folds, gate_tau=TAU)
print(f"fórmula {formula_clean.mean():.4f} | ranker {oof.mean():.4f} | iteraciones {iters}")
print("ranker − fórmula:", ranker_eval.paired_delta(oof, formula_clean))
""")
findings()

md(r"""
## 4. Paso 1b — ¿Ayuda añadir `internal_val_np` al entrenamiento?

**Qué analizamos:** las mismas particiones; en cada una entrenamos **con** y **sin** las moléculas de validación
interna de FPNet, y medimos solo en la partición limpia apartada.

**Qué hallazgo buscamos (escrito antes):** si la media de (con − sin) es > 0 se quedan (`USE_EXTRA = True`); si no,
fuera. Se anota el IC sea cual sea.
""")

code(r"""
extra = set(groups.loc[groups["cohort"] == "internal_val_np", "molecule"])
both = pd.concat([clean, table["internal_val_np"]], ignore_index=True)
oof_x, iters_x = ranker_eval.cross_validate(both, clean_groups, folds, extra_molecules=extra, gate_tau=TAU)
d = ranker_eval.paired_delta(oof_x, oof)
USE_EXTRA = d["mean"] > 0
print(f"con extra {oof_x.mean():.4f} | sin {oof.mean():.4f} | con − sin {d} | USE_EXTRA = {USE_EXTRA}")
print("con extra − fórmula:", ranker_eval.paired_delta(oof_x, formula_clean))
""")
findings()

md(r"""
## 5. Paso 2 — Curva de aprendizaje (¿hacen falta más datos?)

**Qué analizamos:** RR fuera de muestra entrenando con 25%, 50% y 100% de las moléculas de entrenamiento.

**Qué hallazgo buscamos (escrito antes):** si (100% − 50%) tiene IC entero > 0, la curva sigue subiendo → se
redacta la propuesta de fase 2 (reentrenar FPNet por particiones para tener más moléculas fuera de muestra, con las
horas de GPU frente a la cuota). Si no, no hay fase 2.
""")

code(r"""
base, extra_set = (both, extra) if USE_EXTRA else (clean, frozenset())
curve = {1.0: oof_x if USE_EXTRA else oof}
for f in (0.25, 0.5):
    curve[f], _ = ranker_eval.cross_validate(base, clean_groups, folds, extra_molecules=extra_set, fraction=f, gate_tau=TAU)
print({f: round(s.mean(), 4) for f, s in sorted(curve.items())})
print("100% − 50%:", ranker_eval.paired_delta(curve[1.0], curve[0.5]))
print("50% − 25%:", ranker_eval.paired_delta(curve[0.5], curve[0.25]))
""")
findings()

md(r"""
## 6. Pasos 3 y 4 — Modelo final e informe A (una sola mirada)

**Qué analizamos:** entrenamos el modelo final con todas las moléculas de entrenamiento elegidas (número de rondas =
mediana de la validación cruzada) y lo miramos **una vez** en el informe A (np-examples, 250 moléculas, 5 sorteos)
frente a la fórmula. Nada se ajusta con este resultado. Guardamos el modelo y una muestra de 200 filas con sus
puntuaciones esperadas para la auto-comprobación en Kaggle.

**Qué hallazgo buscamos (escrito antes):** IC de (ranker − fórmula) en A. **IC entero < 0 → no se envía.** Sabemos que
este banco no predice el tamaño del efecto en el leaderboard (README), así que solo filtra.
""")

code(r"""
rounds = int(np.median(iters_x if USE_EXTRA else iters))
final = ranker.train(base[~base["gated"]], num_boost_round=rounds)
ra, ra_groups = table["report_a"], groups[groups["cohort"] == "report_a"]
rr_model = ranker_eval.molecule_rr(ra_groups, ranker_eval.group_rr(ra, ranker.predict(final, ra), TAU))
rr_formula = ranker_eval.molecule_rr(ra_groups, ra_groups.set_index("group")["formula_rr"])
print(f"rondas {rounds} | A fórmula {rr_formula.mean():.4f} | A ranker {rr_model.mean():.4f}")
print("A: ranker − fórmula:", ranker_eval.paired_delta(rr_model, rr_formula))
gain = pd.Series(final.feature_importance("gain"), index=final.feature_name())
print((gain / gain.sum()).sort_values(ascending=False).round(3).to_string())
MODEL = ROOT / "models/ranker/ranker_r1r2.txt"
ranker.save(final, MODEL)
check = ra.head(200)[list(ranker_features.FEATURES)].copy()
check["expected"] = ranker.predict(final, check)
check.to_parquet(MODEL.with_name("ranker_check.parquet"), index=False)
print("guardado:", MODEL)
""")
findings()

nb = {"cells": CELLS, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
Path(__file__).resolve().parent.parent.joinpath("notebooks/06_ranker.ipynb").write_text(
    json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written")
```

- [ ] **Step 2: Generate and smoke-test the notebook on the Task 6 smoke output**

```powershell
& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" scripts/build_notebook06.py
```
Then run its code cells against `<scratchpad>\ranker_smoke` (copy the cells into a scratchpad script with `DIR` pointed there and `MODEL` pointed into the scratchpad). With ~30 molecules per cohort the numbers are meaningless; the check is only that every cell runs and the control prints 0. If `min_data_in_leaf=50` leaves too few rows to split on the tiny sample, that is expected (the model is constant) — cells must still run.

- [ ] **Step 3: Commit**

```powershell
git add scripts/build_notebook06.py notebooks/06_ranker.ipynb
git commit -m "Notebook 06: ranker control, CV vs formula, internal_val choice, learning curve, final model + report A" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

- [ ] **Step 4: USER runs notebook 06; Claude fills the findings**

The user runs every cell (restart the kernel first) and saves the notebook. Claude fills each "Qué hallazgo hemos encontrado / Qué significa" from the saved outputs (after the user closes the notebook in the IDE). Decisions recorded in the notebook: control passed; CV filter; `USE_EXTRA`; phase-2 yes/no; report-A filter. **If a filter fails (CI entirely < 0), stop here: no Kaggle work, report to the user.** If phase 2 triggers, write the proposal in README (GPU hours vs the 30 h/week quota) without launching anything.

- [ ] **Step 5: Commit findings**

`models/` and `data/processed/` are git-ignored: the model and the check sample travel only through the Kaggle dataset (Task 8); record their paths and the model's `num_trees()` in the notebook findings.

```powershell
git add notebooks/06_ranker.ipynb
git commit -m "Notebook 06 findings (ranker_r1r2 trained; model file in models/ranker, git-ignored)" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: Kaggle submission (with the user's OK at each push/submit)

**Files:**
- Create: `kaggle/ranker_dataset/dataset-metadata.json`
- Modify: `kaggle/fpnet_submission/fpnet_submission.py`, `kaggle/fpnet_submission/kernel-metadata.json`, `kaggle/README.md`, `README.md`

**Interfaces:**
- Consumes: `models/ranker/ranker_r1r2.txt`, `models/ranker/ranker_check.parquet`, `submission.build_channel2_submission(..., ranker_path=...)`, `ranker.load`, `ranker.predict`.

- [ ] **Step 1: Dataset metadata**

`kaggle/ranker_dataset/dataset-metadata.json`:
```json
{
  "title": "casmi2026-ranker",
  "id": "alherma7/casmi2026-ranker",
  "licenses": [{"name": "other"}]
}
```

- [ ] **Step 2: Kernel changes** in `kaggle/fpnet_submission/fpnet_submission.py`

After the `RUN, V_PROBE, FP_MAX_LIB = ...` line add:
```python
# Trained ranker for the ungated candidates (sub-project C); None = the shipped formula.
RANKER = "ranker_r1r2.txt"
```
Before `start = time.time()` add the self-check:
```python
ranker_path = None
if RANKER is not None:
    import lightgbm
    import numpy as np
    import pandas as pd

    from src import ranker

    ranker_path = find_one(RANKER)
    check = pd.read_parquet(find_one("ranker_check.parquet"))
    got = ranker.predict(ranker.load(ranker_path), check)
    assert np.allclose(got, check["expected"].to_numpy(), atol=1e-6), "ranker self-check failed"
    print(f"lightgbm {lightgbm.__version__}; ranker self-check ok on {len(check)} rows", flush=True)
```
and pass `ranker_path=ranker_path,` to `submission.build_channel2_submission(...)`. Update the module docstring's first line to mention the ranker. In `kernel-metadata.json` append `"alherma7/casmi2026-ranker"` to `dataset_sources`.

- [ ] **Step 3: Pre-register the prediction in `README.md`** (before any push)

Add a bullet after the "Not submitted separately: `39723e6`" bullet:
```markdown
- **Sub-project C: trained ranker, pre-registered (2026-09-28, plan `2026-09-28-subproject-c-ranker.md`).**
  One change vs the shipped R1+R2 v=4 (0.317): the ungated candidates are ordered by LightGBM
  lambdarank (`models/ranker/ranker_r1r2.txt`) instead of the formula; same FPNet views, pool and
  gate. Local (notebook 06): CV ranker − formula = <mean> CI [<low>, <high>] on <n> clean
  molecules; report A = <mean> CI [<low>, <high>]. Adopt if LB > 0.319 (0.317 + resolution 0.002).
  Prediction: > 0.319.
```
Fill the `<...>` fields with the numbers from notebook 06's saved outputs (they exist by then; nothing is guessed).

- [ ] **Step 4: Tests + commit**

Run: `& "C:\Users\alher\anaconda3\envs\casmi2026\python.exe" -m pytest -q` — all pass.
```powershell
git add kaggle/ranker_dataset kaggle/fpnet_submission README.md
git commit -m "Kaggle: ranker dataset, kernel self-check and ranker_path; LB prediction pre-registered" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

- [ ] **Step 5: Ask the user, then upload datasets**

Ask for OK, then (staging dirs in the scratchpad, as in `kaggle/README.md`):
```powershell
$S = "<scratchpad>\ranker_stage"; New-Item -ItemType Directory -Force $S | Out-Null
Copy-Item kaggle/ranker_dataset/dataset-metadata.json, models/ranker/ranker_r1r2.txt, models/ranker/ranker_check.parquet $S
kaggle datasets create -p $S
```
Re-version `alherma7/casmi2026-src` following the "src" commands in `kaggle/README.md` (it must now contain `ranker.py`, `ranker_features.py`, and the new `channel2.py`/`submission.py`). Share both dataset URLs (`https://www.kaggle.com/datasets/alherma7/casmi2026-ranker`, `https://www.kaggle.com/datasets/alherma7/casmi2026-src`).

- [ ] **Step 6: Rehearsal (with the user's OK)**

```powershell
kaggle kernels push -p kaggle/fpnet_submission
kaggle kernels status alherma7/casmi2026-fpnet-submission
```
Share `https://www.kaggle.com/code/alherma7/casmi2026-fpnet-submission`. When complete, download the log/output (`kaggle kernels output alherma7/casmi2026-fpnet-submission -p <scratchpad>\kout`) and check: "ranker self-check ok", "ranker: ranker_r1r2.txt", CPU runtime (~20 min + seconds), `submission.csv` with one row per molecule and 1-25 SMILES each.

- [ ] **Step 7: Submit (only with the user's explicit OK)**

```powershell
kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k alherma7/casmi2026-fpnet-submission -f submission.csv -v <kernel version> -m "R1+R2 v=4 + trained ranker (sub-project C)"
kaggle competitions submissions enveda-CASMI26-molecule-id-mass-spectra
```
Share the submissions page URL.

- [ ] **Step 8: Record the result whatever it is**

In README's sub-project C bullet add: `**Result (<date>): LB = <score>`** → adopted (`RANKER` stays `"ranker_r1r2.txt"`) if > 0.319, otherwise reverted (`RANKER = None` in the kernel, commit) — plus the drift line required by the validation policy: `LB delta / local delta (report A) = <x>`. Commit:
```powershell
git add README.md kaggle/fpnet_submission/fpnet_submission.py
git commit -m "Record sub-project C LB result" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

- [ ] **Step 9: Finish the branch**

Use superpowers:finishing-a-development-branch (whole-branch review, then ask the user about merging `subproject-c-ranker` into master).
