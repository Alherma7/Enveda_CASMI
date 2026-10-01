# Gate-free Ranker Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A LightGBM ranker that orders every candidate (no library gate), trained on Class-1 and Class-2 groups, with per-spectrum library aggregate features, shipped only if the LB reaches ≥ 0.325.

**Architecture:** Channel 1 gains a per-spectrum detail output (the current output becomes its reduction). A pure `src/library_features.py` turns the detail into 10 features, appended by `ranker_features.candidate_features` exactly as the evidence block is, so the table builder and the submission share one code path. The builder gets `--libagg` and a test-like Class-1 condition `class1_tims`; a new training script does regime-weighted OOF CV, filters and the final seed bag; the submission orders by model score alone when the model uses the new features.

**Tech Stack:** Python 3.12 (env `C:\Users\alher\anaconda3\envs\casmi2026\python.exe`), numpy, pandas, LightGBM 4.7.0 (per-row weights verified to change a lambdarank model), pytest. RDKit only on the evidence path.

**Spec:** `docs/superpowers/specs/2026-10-01-gatefree-ranker-design.md`

## Global Constraints

- Adoption: LB ≥ **0.325**; target ≥ 0.34. Every competition submission needs the user's explicit OK and a pre-registered prediction in `docs/decision-log.md` first.
- Report A (np-examples) is never used for training or model choice; one single look with the final bag.
- `predict_channel1` output must stay exactly the same (keys, scores, order).
- The shipped formula path (`model=None`) must stay exactly the same.
- Never load the real `train.parquet` in smoke tests; smoke on reduced parquets in the scratchpad. Real builds/training run on the real file.
- Never run conda operations. RAM ceiling ~5.4 GB RSS. Heavy runs are resumable; if reaped, relaunch.
- Molecule sets via Python sets / pandas `isin`, never `np.isin` on object arrays.
- Python command below: `PY=/c/Users/alher/anaconda3/envs/casmi2026/python.exe` (Git Bash), run from the repo root.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. A molecule whose query spectra have **no library hit at all** (no `LibraryDetail`): libagg features must be all-zero rows, not a crash — test in Task 3.
2. A molecule with **one** query spectrum: `lib_top3` pads with zeros, `lib_nspec` = log1p(1) for hit candidates — test in Task 2.
3. **No FPNet logits** (`fp_raw` None): `lib_x_fz`, `agree_lib`, `agree_analog` = 0, never NaN — test in Task 2.
4. A query row skipped by Channel 1 (NaN mass or empty spectrum) still counts in `n_spectra` and leaves a zero in its column — test in Task 1.
5. A model trained **without** libagg features must keep the gate/pinned ordering in the submission (no silent switch) — test in Task 4.

---

### Task 1: Per-spectrum Channel 1 detail

**Files:**
- Modify: `src/candidates.py` (`ReferenceLibrary`, `build_reference_library`)
- Modify: `src/channel1.py`
- Test: `tests/test_channel1.py`

**Interfaces:**
- Produces: `ReferenceLibrary.adduct: np.ndarray | None` (sorted like the other arrays); `channel1.LibraryDetail(n_spectra: int, per_spectrum: dict[str, np.ndarray], same_adduct: dict[str, float])`; `channel1.predict_channel1_detail(query_df, library, ppm_window=8.5, intensity_floor=0.002, max_peaks=256, intensity_power=1.0, mz_tolerance=0.01) -> dict[str, LibraryDetail]` (entropy arm only; only molecules with ≥ 1 hit); `channel1.detail_to_predictions(details) -> dict[str, list[tuple[str, float]]]`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_channel1.py`)

```python
def _two_spectra_query():
    proton = config.ADDUCTS["[M+H]+"][2]
    return pd.DataFrame(
        {
            "molecule_id": ["m1", "m1", "m1"],
            "precursor_mz": [100.0 + proton, 100.0 + proton, np.nan],
            "adduct": ["[M+H]+", "[M+Na]+", "[M+H]+"],
            "ms2_mzs": [np.array([50.0, 60.0]), np.array([90.0, 95.0]), np.array([50.0])],
            "ms2_normalized_intensities": [np.array([1.0, 0.5]), np.array([1.0, 0.5]), np.array([1.0])],
        }
    )


def test_reference_library_keeps_adducts_in_sorted_order():
    library_df = _make_query_and_library()[1]
    library_df.loc[1, "adduct"] = "[M+Na]+"
    library = candidates.build_reference_library(library_df)
    assert dict(zip(library.inchikey14, library.adduct)) == {"AAAA": "[M+H]+", "BBBB": "[M+Na]+"}


def test_detail_has_one_column_per_query_row_and_zeros_where_skipped():
    library = candidates.build_reference_library(_make_query_and_library()[1])
    detail = channel1.predict_channel1_detail(_two_spectra_query(), library)["m1"]
    assert detail.n_spectra == 3
    assert detail.per_spectrum["AAAA"].shape == (3,)
    assert detail.per_spectrum["AAAA"][0] > 0.9 and detail.per_spectrum["AAAA"][2] == 0.0  # row 2: NaN mass, skipped
    assert detail.per_spectrum["BBBB"][1] > 0.9


def test_detail_same_adduct_only_counts_matching_adducts():
    library = candidates.build_reference_library(_make_query_and_library()[1])  # both references [M+H]+
    detail = channel1.predict_channel1_detail(_two_spectra_query(), library)["m1"]
    # BBBB matches only the [M+Na]+ query row (row 1) -> no same-adduct score
    assert detail.same_adduct["BBBB"] == 0.0
    assert detail.same_adduct["AAAA"] == pytest.approx(detail.per_spectrum["AAAA"][0])


def test_predict_channel1_is_the_reduction_of_the_detail():
    library = candidates.build_reference_library(_make_query_and_library()[1])
    query = _two_spectra_query()
    assert channel1.predict_channel1(query, library) == channel1.detail_to_predictions(
        channel1.predict_channel1_detail(query, library))


def test_detail_omits_molecules_without_hits():
    library = candidates.build_reference_library(_make_query_and_library()[1])
    query = _two_spectra_query()
    query["precursor_mz"] = 500.0
    assert channel1.predict_channel1_detail(query, library) == {}
```

- [ ] **Step 2: Run to verify they fail**

Run: `$PY -m pytest tests/test_channel1.py -q`
Expected: FAIL (`AttributeError: ... 'adduct'` / `predict_channel1_detail` not defined).

- [ ] **Step 3: Implement**

In `src/candidates.py`, add the field after `cleaned_spectra` in `ReferenceLibrary`:

```python
    adduct: np.ndarray | None = None
    """Adduct of each row, same order as `inchikey14` (per-spectrum Channel 1 detail, same-adduct feature)."""
```

and in `build_reference_library` add `adduct = library_df["adduct"].to_numpy()[order]` next to `inchikey14`, and pass `adduct=adduct` to the constructor.

In `src/channel1.py` add (keep imports; add `from dataclasses import dataclass`):

```python
@dataclass
class LibraryDetail:
    """Per-spectrum Channel 1 evidence of one molecule (gate-free ranker spec, 3.1)."""

    n_spectra: int
    """Query rows of the molecule, including rows Channel 1 skips (NaN mass, empty spectrum)."""
    per_spectrum: dict
    """inchikey14 -> (n_spectra,) best entropy score of each query row; 0 = no hit from that row."""
    same_adduct: dict
    """inchikey14 -> best score over hits whose reference adduct equals the query row's adduct (0 if none)."""


def predict_channel1_detail(query_df, library, ppm_window=8.5, intensity_floor=0.002, max_peaks=256,
                            intensity_power=1.0, mz_tolerance=0.01) -> dict:
    """Entropy arm of `predict_channel1`, keeping each query row's score. Only molecules with at least
    one hit are returned. Keys are inserted in first-encounter order, like `predict_channel1`."""
    query_neutral_mass = features.neutral_mass(query_df["precursor_mz"].to_numpy(), query_df["adduct"].to_numpy())
    molecule_ids = query_df["molecule_id"].to_numpy()
    position = query_df.groupby("molecule_id", sort=False).cumcount().to_numpy()
    n_rows = query_df.groupby("molecule_id", sort=False).size().to_dict()
    details: dict = {}
    for row_idx, (_, row) in enumerate(query_df.iterrows()):
        target_mass = query_neutral_mass[row_idx]
        if np.isnan(target_mass):
            continue
        query_mz, query_probs = similarity.clean_spectrum(
            row["ms2_mzs"], row["ms2_normalized_intensities"], precursor_mz=row["precursor_mz"],
            intensity_floor=intensity_floor, max_peaks=max_peaks, intensity_power=intensity_power, entropy_weight=True)
        if len(query_mz) == 0:
            continue
        molecule_id = molecule_ids[row_idx]
        for i in candidates_within_ppm(library, target_mass, ppm_window):
            ref_mz, ref_probs = library.cleaned_mz[i], library.cleaned_probs[i]
            if len(ref_mz) == 0:
                continue
            score = similarity.entropy_similarity(query_mz, query_probs, ref_mz, ref_probs, mz_tolerance)
            detail = details.get(molecule_id)
            if detail is None:
                detail = details[molecule_id] = LibraryDetail(int(n_rows[molecule_id]), {}, {})
            key = library.inchikey14[i]
            scores = detail.per_spectrum.get(key)
            if scores is None:
                scores = detail.per_spectrum[key] = np.zeros(detail.n_spectra)
                detail.same_adduct[key] = 0.0
            pos = position[row_idx]
            if score > scores[pos]:
                scores[pos] = score
            if library.adduct is not None and library.adduct[i] == row["adduct"] and score > detail.same_adduct[key]:
                detail.same_adduct[key] = score
    return details


def detail_to_predictions(details: dict) -> dict:
    """`predict_channel1`'s output (max per key, sorted by descending score) from the per-spectrum detail."""
    return {mid: sorted(((key, float(s.max())) for key, s in d.per_spectrum.items()), key=lambda item: -item[1])
            for mid, d in details.items()}
```

and at the top of `predict_channel1`'s body (after the docstring):

```python
    if entropy_weight:
        return detail_to_predictions(predict_channel1_detail(
            query_df, library, ppm_window, intensity_floor, max_peaks, intensity_power, mz_tolerance))
```

(The rest of the function then only runs the cosine arm; leave it unchanged.)

Note on equality: the old code stored a key at its first scored encounter even with score 0 (`score > -1.0`); the detail also creates the key at first encounter (array of zeros), so `max` and insertion order are identical.

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest tests/test_channel1.py tests/test_candidates.py tests/test_submission.py -q`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/candidates.py src/channel1.py tests/test_channel1.py
git commit -m "channel1: per-spectrum detail (LibraryDetail); predict_channel1 entropy arm is its reduction"
```

---

### Task 2: Library aggregate features (pure)

**Files:**
- Create: `src/library_features.py`
- Modify: `src/ranker_features.py` (`LIBAGG_FEATURES`, append block in `candidate_features`)
- Modify: `src/channel2.py` (`CandidateArrays.libagg` field only)
- Test: `tests/test_library_features.py`, `tests/test_ranker_features.py`

**Interfaces:**
- Consumes: nothing from Task 1 at runtime (arrays only).
- Produces: `ranker_features.LIBAGG_FEATURES` (10 names, order below); `library_features.libagg_columns(lib, per_spectrum, same_adduct, fp_raw, analog, tan_zero_shift) -> dict[str, np.ndarray]`; `CandidateArrays.libagg: dict | None = None` holding `{"per_spectrum": (n, n_q) array, "same_adduct": (n,), "tan_zero_shift": (n,)}`; `candidate_features` returns columns `FEATURES + [EVIDENCE_FEATURES] + [LIBAGG_FEATURES]`.

- [ ] **Step 1: Write the failing tests**

`tests/test_library_features.py`:

```python
import numpy as np
import pytest

from src import library_features
from src.ranker_features import LIBAGG_FEATURES


def _inputs(fp=(3.0, 1.0, 2.0)):
    lib = np.array([0.9, 0.5, 0.0])
    per_spectrum = np.array([[0.9, 0.8, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0]])
    same_adduct = np.array([0.9, 0.0, 0.0])
    analog = np.array([0.1, 0.7, 0.2])
    tan0 = np.array([1.0, 0.0, 0.3])
    return lib, per_spectrum, same_adduct, None if fp is None else np.array(fp), analog, tan0


def test_names_and_order():
    out = library_features.libagg_columns(*_inputs())
    assert tuple(out) == LIBAGG_FEATURES
    assert len(LIBAGG_FEATURES) == 10


def test_values():
    out = library_features.libagg_columns(*_inputs())
    assert np.allclose(out["lib_mean"], [1.7 / 3, 0.5 / 3, 0.0])
    assert np.allclose(out["lib_top3"], [1.7 / 3, 0.5 / 3, 0.0])
    assert np.allclose(out["lib_nspec"], np.log1p([2 / 3, 1 / 3, 0.0]))
    assert np.allclose(out["lib_same_adduct"], [0.9, 0.0, 0.0])
    assert np.allclose(out["lib_rank"], [1.0, 2 / 3, 0.0])      # 1 - (rank-1)/n, 0 where lib = 0
    assert np.allclose(out["lib_gap"], [0.0, -0.4, -0.9])
    # fp ranks: [1, 3, 2] -> normalised (rank-1)/(n-1) = [0, 1, 0.5]
    assert np.allclose(out["lib_x_fz"], [0.9, 0.0, 0.0])
    assert np.allclose(out["agree_lib"], 1.0)                   # library-best = candidate 0, FPNet-best too
    assert np.allclose(out["agree_analog"], 0.0)                # analog-best = candidate 1, FPNet-worst
    assert np.allclose(out["tan_zero_shift"], [1.0, 0.0, 0.3])


def test_single_spectrum_pads_top3_with_zeros():
    lib, ps, sa, fp, analog, tan0 = _inputs()
    out = library_features.libagg_columns(lib, ps[:, :1], sa, fp, analog, tan0)
    assert np.allclose(out["lib_top3"], [0.3, 0.0, 0.0])
    assert np.allclose(out["lib_nspec"], np.log1p([1.0, 0.0, 0.0]))


def test_without_fpnet_and_without_hits():
    lib, ps, sa, _fp, analog, tan0 = _inputs(fp=None)
    out = library_features.libagg_columns(lib, ps, sa, None, analog, tan0)
    for name in ("lib_x_fz", "agree_lib", "agree_analog"):
        assert np.all(out[name] == 0.0)
    out = library_features.libagg_columns(np.zeros(3), np.zeros((3, 2)), np.zeros(3), np.array([1.0, 2.0, 3.0]),
                                          np.zeros(3), np.zeros(3))
    assert all(np.isfinite(v).all() for v in out.values())
    assert np.all(out["agree_lib"] == 0.0) and np.all(out["lib_rank"] == 0.0)


def test_single_candidate():
    out = library_features.libagg_columns(np.array([0.5]), np.array([[0.5]]), np.array([0.5]), np.array([1.0]),
                                          np.array([0.0]), np.array([0.0]))
    assert out["lib_rank"][0] == 1.0 and out["lib_x_fz"][0] == pytest.approx(0.5)
```

Append to `tests/test_ranker_features.py`:

```python
def test_libagg_block_is_appended_after_the_base_features():
    arrays = _arrays()
    arrays.libagg = {"per_spectrum": np.array([[0.0], [0.9], [0.0]]), "same_adduct": np.array([0.0, 0.9, 0.0]),
                     "tan_zero_shift": np.zeros(3)}
    out = ranker_features.candidate_features(arrays, 300.0, 1, PARAMS)
    assert list(out.columns) == list(ranker_features.FEATURES) + list(ranker_features.LIBAGG_FEATURES)
    assert out["lib_mean"].tolist() == pytest.approx([0.0, 0.9, 0.0])
    assert (out.dtypes == np.float32).all()
```

(add `import pytest` at the top of `tests/test_ranker_features.py` if missing).

- [ ] **Step 2: Run to verify they fail**

Run: `$PY -m pytest tests/test_library_features.py tests/test_ranker_features.py -q`
Expected: FAIL (`ModuleNotFoundError: src.library_features`).

- [ ] **Step 3: Implement**

In `src/ranker_features.py`, after `EVIDENCE_FEATURES`:

```python
LIBAGG_FEATURES = ("lib_mean", "lib_top3", "lib_nspec", "lib_same_adduct", "lib_rank", "lib_gap",
                   "lib_x_fz", "agree_lib", "agree_analog", "tan_zero_shift")
"""Gate-free ranker (spec 2026-10-01): per-spectrum library aggregates and FPNet/library agreement, appended after
the evidence block when `arrays.libagg` is set. Idea from Özer's engine (library block), reimplemented."""
```

and in `candidate_features`, replace the tail (from `names = FEATURES`) with:

```python
    names = FEATURES
    if arrays.evidence is not None:
        columns.update(arrays.evidence)
        names = names + EVIDENCE_FEATURES
    if arrays.libagg is not None:
        from src import library_features

        columns.update(library_features.libagg_columns(
            arrays.lib, arrays.libagg["per_spectrum"], arrays.libagg["same_adduct"],
            None if arrays.fp is None else fp_raw, analog, arrays.libagg["tan_zero_shift"]))
        names = names + LIBAGG_FEATURES
    return pd.DataFrame({name: np.asarray(columns[name], dtype=np.float32) for name in names})
```

In `src/channel2.py` `CandidateArrays`, add after `evidence`:

```python
    libagg: dict | None = None
    """Gate-free ranker inputs: {"per_spectrum": (n, n_q), "same_adduct": (n,), "tan_zero_shift": (n,)}."""
```

Create `src/library_features.py`:

```python
"""Library aggregate features of the gate-free ranker (spec 2026-10-01, 3.2). Pure numpy, no RDKit: called by
`ranker_features.candidate_features` on both the table builder's and the submission's path. The idea (per-spectrum
library consistency, FPNet/library agreement) comes from Özer's public engine; this is our own implementation."""
import numpy as np

from src.ranker_features import LIBAGG_FEATURES


def _rank(x: np.ndarray) -> np.ndarray:
    """1 = largest; ties share the best rank."""
    order = np.argsort(-x, kind="stable")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(1, len(x) + 1)
    for value in np.unique(x):
        same = x == value
        ranks[same] = ranks[same].min()
    return ranks


def libagg_columns(lib, per_spectrum, same_adduct, fp_raw, analog, tan_zero_shift) -> dict:
    lib = np.asarray(lib, np.float64)
    ps = np.asarray(per_spectrum, np.float64)
    n = len(lib)
    padded = np.pad(ps, ((0, 0), (0, max(0, 3 - ps.shape[1]))))
    lib_rank = np.where(lib > 0, 1.0 - (_rank(lib) - 1.0) / n, 0.0)
    out = {
        "lib_mean": ps.mean(axis=1),
        "lib_top3": np.sort(padded, axis=1)[:, -3:].mean(axis=1),
        "lib_nspec": np.log1p((ps > 0).mean(axis=1)),
        "lib_same_adduct": np.asarray(same_adduct, np.float64),
        "lib_rank": lib_rank,
        "lib_gap": lib - lib.max(),
    }
    analog = np.asarray(analog, np.float64)
    if fp_raw is None:
        zeros = np.zeros(n)
        out.update(lib_x_fz=zeros, agree_lib=zeros, agree_analog=zeros)
    else:
        mr = (_rank(np.asarray(fp_raw, np.float64)) - 1.0) / max(n - 1, 1)  # 0 = FPNet's best
        agree_lib = 1.0 - mr[int(np.argmax(lib))] if lib.max() > 0 else 0.0
        agree_analog = 1.0 - mr[int(np.argmax(analog))] if analog.max() > 0 else 0.0
        out.update(lib_x_fz=lib * (1.0 - mr), agree_lib=np.full(n, agree_lib), agree_analog=np.full(n, agree_analog))
    out["tan_zero_shift"] = np.asarray(tan_zero_shift, np.float64)
    return {name: out[name] for name in LIBAGG_FEATURES}
```

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest tests/test_library_features.py tests/test_ranker_features.py tests/test_channel2.py -q`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/library_features.py src/ranker_features.py src/channel2.py tests/test_library_features.py tests/test_ranker_features.py
git commit -m "library_features: per-spectrum library aggregates + FPNet/library agreement (LIBAGG_FEATURES)"
```

---

### Task 3: Candidate arrays carry the libagg inputs

**Files:**
- Modify: `src/channel2.py` (`candidate_arrays`)
- Test: `tests/test_channel2.py`

**Interfaces:**
- Consumes: `channel1.LibraryDetail` (Task 1), `CandidateArrays.libagg` (Task 2).
- Produces: `candidate_arrays(..., lib_detail=None, with_libagg=False)`; with `with_libagg=True`, `arrays.libagg` is filled (all-zero `(n, 1)` per-spectrum matrix when `lib_detail` is None). `ZERO_SHIFT_DA = 0.01` module constant.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_channel2.py`)

```python
def test_candidate_arrays_libagg_inputs(tmp_path):
    from src import channel1

    pool, index, query = _setup(tmp_path)
    params = channel2.Channel2Params()
    evidence = channel2.gather_evidence(query, pool, index, params)
    detail = channel1.LibraryDetail(2, {"Y": np.array([0.0, 0.7])}, {"Y": 0.7})
    arrays = channel2.candidate_arrays(evidence, pool, index, {"Y": 0.7}, params, lib_detail=detail, with_libagg=True)
    assert arrays.keys.tolist() == ["X", "Y"]
    assert arrays.libagg["per_spectrum"].tolist() == [[0.0, 0.0], [0.0, 0.7]]
    assert arrays.libagg["same_adduct"].tolist() == [0.0, 0.7]
    assert arrays.libagg["tan_zero_shift"].tolist() == [0.0, 0.0]  # the only analog (R) is 14 Da away


def test_candidate_arrays_libagg_without_hits_and_off_by_default(tmp_path):
    pool, index, query = _setup(tmp_path)
    params = channel2.Channel2Params()
    evidence = channel2.gather_evidence(query, pool, index, params)
    assert channel2.candidate_arrays(evidence, pool, index, {}, params).libagg is None
    arrays = channel2.candidate_arrays(evidence, pool, index, {}, params, with_libagg=True)
    assert arrays.libagg["per_spectrum"].shape == (2, 1) and not arrays.libagg["per_spectrum"].any()


def test_tan_zero_shift_uses_same_mass_analogs(tmp_path):
    pool, index, query = _setup(tmp_path)
    params = channel2.Channel2Params()
    evidence = channel2.gather_evidence(query, pool, index, params)
    index.neutral_mass[:] = evidence.target_mass  # pretend R has the target's mass
    arrays = channel2.candidate_arrays(evidence, pool, index, {}, params, with_libagg=True)
    assert arrays.libagg["tan_zero_shift"].tolist() == pytest.approx(arrays.tanimoto.max(axis=1).tolist())
```

- [ ] **Step 2: Run to verify they fail**

Run: `$PY -m pytest tests/test_channel2.py -q -k libagg`
Expected: FAIL (`unexpected keyword argument 'lib_detail'`).

- [ ] **Step 3: Implement** in `src/channel2.py`

Add near the top-level constants: `ZERO_SHIFT_DA = 0.01  # analog at the target's own mass (gate-free ranker, tan_zero_shift)`.

Change the signature of `candidate_arrays` to add, after `with_evidence: bool = False`:

```python
    lib_detail=None,
    with_libagg: bool = False,
```

and before the `return CandidateArrays(`:

```python
    libagg = None
    if with_libagg:
        n_q = lib_detail.n_spectra if lib_detail is not None else 1
        per_spectrum = np.zeros((len(cand), n_q))
        same_adduct = np.zeros(len(cand))
        if lib_detail is not None:
            for i, key in enumerate(keys):
                scores = lib_detail.per_spectrum.get(key)
                if scores is not None:
                    per_spectrum[i] = scores
                    same_adduct[i] = lib_detail.same_adduct.get(key, 0.0)
        zero_shift = np.abs(index.neutral_mass[rows] - evidence.target_mass) <= ZERO_SHIFT_DA
        tan0 = tanimoto[:, zero_shift].max(axis=1) if zero_shift.any() and len(cand) else np.zeros(len(cand))
        libagg = {"per_spectrum": per_spectrum, "same_adduct": same_adduct, "tan_zero_shift": tan0}
```

and pass `libagg=libagg` to `CandidateArrays(...)`.

- [ ] **Step 4: Run tests**

Run: `$PY -m pytest tests/test_channel2.py tests/test_ranker_features.py -q`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/channel2.py tests/test_channel2.py
git commit -m "channel2.candidate_arrays: libagg inputs (per-spectrum matrix, same adduct, zero-shift analog Tanimoto)"
```

---

### Task 4: Free ordering, model detection, submission wiring

**Files:**
- Modify: `src/ranker.py`, `src/ranker_eval.py`, `src/channel2.py` (`rank_evidence`, `predict_channel2`), `src/submission.py`
- Test: `tests/test_ranker.py`, `tests/test_ranker_eval.py`, `tests/test_channel2.py`

**Interfaces:**
- Consumes: Tasks 1-3.
- Produces: `ranker.order_candidates_free(scores, mass_error) -> np.ndarray`; `ranker.uses_libagg(model) -> bool`; `ranker.load`/`load_bag` default `feature_names` include `LIBAGG_FEATURES`; `ranker_eval.group_rr(..., free: bool = False)`; `rank_evidence(..., lib_detail=None)`; `predict_channel2(..., lib_details: dict | None = None)`; `build_channel2_submission` computes `predict_channel1_detail` when the ranker uses libagg.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_ranker.py`:

```python
def test_free_ordering_ignores_the_library_gate():
    order = ranker.order_candidates_free(np.array([0.1, 0.9, 0.9]), np.array([0.0, 0.002, 0.001]))
    assert order.tolist() == [2, 1, 0]


def test_uses_libagg():
    from src.ranker_features import FEATURES, LIBAGG_FEATURES

    class Stub:
        def __init__(self, names):
            self.names = names

        def feature_name(self):
            return list(self.names)

    assert ranker.uses_libagg(Stub(FEATURES + LIBAGG_FEATURES))
    assert not ranker.uses_libagg(Stub(FEATURES))
```

Append to `tests/test_ranker_eval.py`:

```python
def test_group_rr_free_ignores_the_gate():
    frame = pd.DataFrame({"group": [0, 0], "label": [0, 1], "lib": [0.9, 0.0], "mass_error_da": [0.0, 0.0]})
    scores = np.array([0.0, 1.0])
    assert ranker_eval.group_rr(frame, scores, gate_tau=0.8)[0] == 0.5
    assert ranker_eval.group_rr(frame, scores, gate_tau=0.8, free=True)[0] == 1.0
```

Append to `tests/test_channel2.py`:

```python
class _LibaggStub:
    """Scores = lib_mean; uses FEATURES + LIBAGG_FEATURES, no evidence block (no RDKit)."""

    best_iteration = 0

    def feature_name(self):
        from src.ranker_features import FEATURES, LIBAGG_FEATURES

        return list(FEATURES + LIBAGG_FEATURES)

    def predict(self, x, num_iteration=None):
        return -x[:, self.feature_name().index("lib_mean")]  # prefers LOW lib_mean: proves the gate is gone


def test_libagg_model_orders_without_the_gate(tmp_path):
    from src import channel1

    pool, index, query = _setup(tmp_path)
    params = channel2.Channel2Params(gate_tau=0.5)
    evidence = channel2.gather_evidence(query, pool, index, params)
    detail = channel1.LibraryDetail(1, {"X": np.array([0.9])}, {"X": 0.9})
    ranked = channel2.rank_evidence(evidence, pool, index, {"X": 0.9}, params, model=_LibaggStub(), lib_detail=detail)
    assert ranked == ["Y", "X"]  # with the gate, X (lib 0.9 >= 0.5) would be first


def test_model_without_libagg_keeps_the_gate(tmp_path):
    pool, index, query = _setup(tmp_path)
    params = channel2.Channel2Params(gate_tau=0.5)
    evidence = channel2.gather_evidence(query, pool, index, params)
    ranked = channel2.rank_evidence(evidence, pool, index, {"Y": 0.9}, params, model=_fp_model())
    assert ranked[0] == "Y"
```

- [ ] **Step 2: Run to verify they fail**

Run: `$PY -m pytest tests/test_ranker.py tests/test_ranker_eval.py tests/test_channel2.py -q`
Expected: FAIL (`order_candidates_free`, `uses_libagg`, `free`, `lib_detail` missing).

- [ ] **Step 3: Implement**

`src/ranker.py`: import `LIBAGG_FEATURES` alongside the others; add

```python
def order_candidates_free(scores, mass_error) -> np.ndarray:
    """Gate-free ranker (spec 2026-10-01, 3.6): model score descending, ties by smaller mass error."""
    return np.lexsort((np.asarray(mass_error, dtype=np.float64), -np.asarray(scores, dtype=np.float64)))


def uses_libagg(model) -> bool:
    """A model trained with any library-aggregate feature is gate-free: it needs the libagg block and the free order."""
    return any(name in LIBAGG_FEATURES for name in model.feature_name())
```

and change both defaults `feature_names=FEATURES + EVIDENCE_FEATURES` (in `load_bag` and `load`) to `feature_names=FEATURES + EVIDENCE_FEATURES + LIBAGG_FEATURES`.

`src/ranker_eval.py` `group_rr`: add parameter `free: bool = False` and in the loop:

```python
        if free:
            order = ranker.order_candidates_free(scores[part], mass_error[part])
        elif pinned:
```

(the existing `pinned` / default branches follow unchanged).

`src/channel2.py` `rank_evidence`: add parameter `lib_detail=None` (after `query_rows=None`); in the model branch:

```python
        with_evidence = ranker.uses_evidence(model)
        with_libagg = ranker.uses_libagg(model)
        arrays = candidate_arrays(evidence, pool, index, lib_hits, params, exclude, z, fp_packed,
                                  z_views=z_views, query_rows=query_rows, with_evidence=with_evidence,
                                  lib_detail=lib_detail, with_libagg=with_libagg)
        if len(arrays.keys) == 0:
            return []
        feats = ranker_features.candidate_features(arrays, evidence.target_mass, n_spectra, params)
        scores = ranker.predict(model, feats)
        if with_libagg:
            order = ranker.order_candidates_free(scores, arrays.mass_error)
        elif with_evidence:
```

(the existing pinned / default ordering lines follow unchanged).

`predict_channel2`: add parameter `lib_details: dict | None = None` and pass `lib_detail=None if lib_details is None else lib_details.get(molecule_id)` in the `rank_evidence(...)` call.

`src/submission.py` `build_channel2_submission`: replace

```python
    lib_predictions = channel1.predict_channel1(test_df, library, ppm_window=ppm_window, entropy_weight=True)
```

with

```python
    lib_details = None
    gate_free = False
    if ranker_model is not None:
        from src import ranker as ranker_mod  # lightgbm only on the ranker path

        gate_free = ranker_mod.uses_libagg(ranker_model)
    if gate_free:
        lib_details = channel1.predict_channel1_detail(test_df, library, ppm_window=ppm_window)
        lib_predictions = channel1.detail_to_predictions(lib_details)
    else:
        lib_predictions = channel1.predict_channel1(test_df, library, ppm_window=ppm_window, entropy_weight=True)
```

Then pass `lib_details=lib_details` to `channel2.predict_channel2(...)`. Mention the gate-free model in the docstring's `ranker_path` sentence: "a libagg model orders every candidate by its score (no gate)".

- [ ] **Step 4: Run the full suite**

Run: `$PY -m pytest -q`
Expected: all PASS (329 + the new tests).

- [ ] **Step 5: Commit**

```bash
git add src/ranker.py src/ranker_eval.py src/channel2.py src/submission.py tests/test_ranker.py tests/test_ranker_eval.py tests/test_channel2.py
git commit -m "Gate-free ordering: order_candidates_free, uses_libagg, group_rr(free=), libagg wired through rank_evidence and the submission"
```

---

### Task 5: Table builder: `--libagg` and the test-like Class-1 condition

**Files:**
- Modify: `src/ranker_data.py` (`class1_tims_keys`, `QUERY_LIBS["class1_tims"]`)
- Modify: `scripts/build_ranker_dataset.py`
- Test: `tests/test_ranker_data.py`

**Interfaces:**
- Consumes: Tasks 1-4.
- Produces: `ranker_data.class1_tims_keys(rows: pd.DataFrame) -> list[str]` (columns `inchikey14`, `ingest_lib`, `instrument_type`); builder flags `--libagg` and `--condition class1_tims`; output dirs default `data/processed/ranker_gf` (class2), `ranker_gf_c1` (class1), `ranker_gf_c1t` (class1_tims) when `--libagg`; parquet columns `PART_COLUMNS + EVIDENCE_FEATURES? + LIBAGG_FEATURES`; cohort name `class1_tims`.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_ranker_data.py`)

```python
def test_class1_tims_keys_need_an_enveda180_spectrum_and_another_instrument():
    rows = pd.DataFrame({
        "inchikey14": ["A", "A", "B", "C", "C", "D"],
        "ingest_lib": ["enveda-180", "gnps", "enveda-180", "enveda-180", "enveda-np-examples", "gnps"],
        "instrument_type": ["timsTOF", "Orbitrap", "timsTOF", "timsTOF", "timsTOF", "qTof"],
    })
    assert ranker_data.class1_tims_keys(rows) == ["A"]  # B: no other instrument; C: other row is timsTOF; D: no enveda-180


def test_query_libs_has_class1_tims():
    assert ranker_data.QUERY_LIBS["class1_tims"] == ("enveda-180",)
```

- [ ] **Step 2: Run to verify they fail**

Run: `$PY -m pytest tests/test_ranker_data.py -q`
Expected: FAIL (`class1_tims_keys` missing).

- [ ] **Step 3: Implement**

`src/ranker_data.py`: add `"class1_tims": ("enveda-180",),` to `QUERY_LIBS`, and

```python
def class1_tims_keys(rows: pd.DataFrame) -> list[str]:
    """Test-like Class-1 molecules (gate-free ranker spec, 3.4): an enveda-180 (timsTOF) spectrum to query with and
    at least one spectrum from a non-timsTOF instrument to stay as the public reference."""
    tims = rows["instrument_type"].astype(str).str.contains("tims", case=False).to_numpy()
    e180 = set(rows.loc[(rows["ingest_lib"] == "enveda-180").to_numpy() & tims, "inchikey14"])
    other = set(rows.loc[~tims, "inchikey14"])
    return sorted(e180 & other)
```

`scripts/build_ranker_dataset.py`:

1. Imports: add `library_features` is not needed; add `from src.ranker_features import LIBAGG_FEATURES` usage via `ranker_features.LIBAGG_FEATURES`.
2. `COHORT_ORDER = ("tuning", "report_b", "report_a", "internal_val_np", "class1_tims")`.
3. Arguments: `--condition` choices `("class2", "class1", "class1_tims")`; add
   `parser.add_argument("--libagg", action="store_true", help="per-spectrum library aggregates (gate-free ranker, spec 2026-10-01)")`.
4. Default output: replace the `args.out is None` block with

```python
    if args.out is None:
        base = {"class2": "ranker", "class1": "ranker_c1", "class1_tims": "ranker_c1t"}[args.condition]
        args.out = config.DATA_PROCESSED_DIR / (base.replace("ranker", "ranker_gf") if args.libagg else base)
```

5. Sets: after the existing `sets[...]` lines and the `--limit` slice, replace the leak assertion and the class1 block with

```python
    class1 = args.condition in ("class1", "class1_tims")
    if args.condition == "class1_tims":
        rows = pd.read_parquet(args.train, columns=["inchikey14", "ingest_lib", "instrument_type"])
        keys = ranker_data.class1_tims_keys(rows)
        del rows
        assert not set(keys) & (set(cohorts["report_a"]) | set(cohorts["report_b"])), "report cohort in class1_tims"
        sets = {"class1_tims": keys[:args.limit] if args.limit else keys}
        # in sample for FPNet on purpose: test Class-1 molecules are FPNet training structures too (spec 3.4)
        pairs = {f"{key}|enveda-180" for key in sets["class1_tims"]}
        query_rows = (meta["inchikey14"] + "|" + meta["ingest_lib"]).isin(pairs).to_numpy()
        ref_meta = meta.loc[~query_rows]
    else:
        fpnet_data.assert_no_leak(set(cohorts["train"]), sets)  # FPNet never trained on any of them
    if args.condition == "class1":
```

   (the existing class1 block body follows, now under `if args.condition == "class1":`; replace the old `class1 = args.condition == "class1"` line at the top by nothing — `class1` is defined here.) Note `meta` must be loaded before this block (it already is).
6. Per-chunk loop: replace `lib_pred = channel1.predict_channel1(q, library, ppm_window=8.5, entropy_weight=True)` with

```python
                    if args.libagg:
                        details = channel1.predict_channel1_detail(q, library, ppm_window=8.5)
                        lib_pred = channel1.detail_to_predictions(details)
                    else:
                        details = {}
                        lib_pred = channel1.predict_channel1(q, library, ppm_window=8.5, entropy_weight=True)
```

   and add to the `channel2.candidate_arrays(...)` call: `lib_detail=details.get(mid), with_libagg=args.libagg`.
7. Columns: `columns = PART_COLUMNS + (list(ranker_features.EVIDENCE_FEATURES) if args.evidence else []) + (list(ranker_features.LIBAGG_FEATURES) if args.libagg else [])`.
8. `build.json`: add `"libagg": args.libagg` and, for every cohort, the truth-lib median: `"truth_lib_median": groups.groupby("cohort")["truth_lib"].median().round(4).to_dict()`.

- [ ] **Step 4: Unit tests + smoke run on a reduced parquet**

Run: `$PY -m pytest tests/test_ranker_data.py -q` → PASS.

Build the reduced parquet once (scratchpad; never the real file in smoke tests — the reduced file is a row subset written by pyarrow, not loaded whole into pandas):

```bash
SCR=/c/Users/alher/AppData/Local/Temp/claude/C--Users-alher-Desktop-Enveda-CASMI/a0900e53-5e01-4509-b31f-d05a819dfdf5/scratchpad
$PY - <<'EOF'
import pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa, sys
sys.path.insert(0, ".")
from src import config, fpnet_data, ranker_data
import pandas as pd
c = fpnet_data.load_cohorts()
rows = pd.read_parquet(config.TRAIN_PARQUET, columns=["inchikey14", "ingest_lib", "instrument_type"])
keys = set(c["tuning"][:40]) | set(c["report_b"][:40]) | set(c["report_a"][:40]) | set(ranker_data.class1_tims_keys(rows)[:40])
t = pq.read_table(config.TRAIN_PARQUET, filters=[("inchikey14", "in", sorted(keys))])
pq.write_table(t, sys.argv[1] if len(sys.argv) > 1 else "SCRATCH/gf_smoke.parquet")
print(t.num_rows)
EOF
```

(replace `SCRATCH` with `$SCR`). Then:

```bash
$PY scripts/build_ranker_dataset.py --train $SCR/gf_smoke.parquet --limit 20 --draws 2 --evidence --libagg --out $SCR/gf_c2
$PY scripts/build_ranker_dataset.py --train $SCR/gf_smoke.parquet --limit 20 --draws 2 --evidence --libagg --condition class1 --out $SCR/gf_c1
$PY scripts/build_ranker_dataset.py --train $SCR/gf_smoke.parquet --limit 20 --draws 2 --evidence --libagg --condition class1_tims --out $SCR/gf_c1t
```

Expected: each finishes, writes `build.json` with `"libagg": true`; `class1_tims` has `truth_lib_positive` > 0; Class-2 truths never gated (assertion inside); every table contains the 10 `LIBAGG_FEATURES` columns with finite values (check with a one-liner `pd.read_parquet(...)[list(LIBAGG_FEATURES)].describe()`).

- [ ] **Step 5: Commit**

```bash
git add src/ranker_data.py scripts/build_ranker_dataset.py tests/test_ranker_data.py
git commit -m "build_ranker_dataset: --libagg (per-spectrum library columns) and the test-like Class-1 condition class1_tims"
```

---

### Task 6: Real table builds

**Files:** none (data under `data/processed/ranker_gf*`, gitignored); record in the ledger.

- [ ] **Step 1: Class 2** (four cohorts, 5 draws):

```bash
$PY scripts/build_ranker_dataset.py --evidence --libagg > $SCR/build_gf_c2.log 2>&1
```

Run in the background; it is resumable (finished chunks are skipped on a rerun). Check memory (< 5.4 GB RSS) in the first chunk.

- [ ] **Step 2: Class 1** (tuning, internal_val_np, report_a): `$PY scripts/build_ranker_dataset.py --evidence --libagg --condition class1 > $SCR/build_gf_c1.log 2>&1`

- [ ] **Step 3: Class 1 tims**: `$PY scripts/build_ranker_dataset.py --evidence --libagg --condition class1_tims > $SCR/build_gf_c1t.log 2>&1`

Run the three sequentially (never two at once: RAM).

- [ ] **Step 4: Sanity checks** — from each `build.json`: recall per cohort comparable to the previous `ranker_ev` / `ranker_c1_ev` builds (±0.02); class1_tims truth_lib median near the prior 0.792 and `truth_gated` near 0.46; no NaN in any feature column. Write the numbers into the ledger `.superpowers/sdd/2026-10-01-gatefree-ranker/progress.md`.

---

### Task 7: Training script: regime-weighted OOF, filters, final bag

**Files:**
- Modify: `src/ranker.py` (`train(..., weight_col=None)`)
- Create: `scripts/train_ranker_gatefree.py`
- Test: `tests/test_ranker.py`

**Interfaces:**
- Consumes: tables from Task 6 (`ranker_gf`, `ranker_gf_c1`, `ranker_gf_c1t`), `ranker_eval.group_rr(free=True)`, `ranker_eval.paired_delta`, `ranker_eval.assign_folds`.
- Produces: `ranker.train(..., weight_col: str | None = None)` (per-row weights from that column; also used for the validation set); results in `data/processed/ranker_gf/results/` (`plumbing.json`, `regimes.csv`, `lib_response.csv`, `report_a.csv`, `run.json`); final bag `models/ranker/ranker_gatefree_s{seed}.txt` + `_check.parquet`.

- [ ] **Step 1: Write the failing test** (append to `tests/test_ranker.py`)

```python
def test_train_uses_row_weights():
    frame = synthetic(seed=1)
    frame["w"] = np.where(frame["group"] < 100, 5.0, 1.0)
    a = ranker.train(frame, num_boost_round=20)
    b = ranker.train(frame, num_boost_round=20, weight_col="w")
    assert not np.allclose(ranker.predict(a, frame), ranker.predict(b, frame))
```

- [ ] **Step 2: Run to verify it fails**

Run: `$PY -m pytest tests/test_ranker.py -q -k weights` → FAIL (`unexpected keyword argument 'weight_col'`).

- [ ] **Step 3: Implement**

`src/ranker.py`: `_dataset(frame, feature_names, reference=None, weight_col=None)` passes `weight=None if weight_col is None else frame[weight_col].to_numpy(np.float64)` to `lgb.Dataset`; `train(..., weight_col: str | None = None)` forwards it to both `_dataset` calls.

Create `scripts/train_ranker_gatefree.py`:

```python
"""Gate-free ranker (spec 2026-10-01, 3.5 / 3.7): regime-weighted OOF CV, local filters and the final seed bag.

Trains LightGBM lambdarank on ALL candidate rows (no gate, no lib = 0 filter) of Class-2 groups (tuning, report_b,
internal_val_np) and Class-1 groups (tuning, internal_val_np from ranker_gf_c1; class1_tims from ranker_gf_c1t),
5 folds by molecule, group weights so that total Class-1 : Class-2 weight = --c1-weight (default 16:45).
Model order = score only (`group_rr(free=True)`); formula baseline = the shipped gate order. Writes <data>/results/:
  plumbing.json     formula_score through the free order vs the gated formula: differing groups (gated ones expected)
  regimes.csv       OOF ranker - formula per regime (class2, class1_np, class1_tims), molecule-level paired CI [filter 3]
  lib_response.csv  class1_tims OOF: mean score by lib bin within max_lib bins                               [filter 4]
  report_a.csv      final bag on report A, A2 and A1, split by the formula's top-1 having a library hit       [filter 5]
  run.json          features, weights, rounds, CV iterations, filter verdicts

    python scripts/train_ranker_gatefree.py                                 # real run
    python scripts/train_ranker_gatefree.py --data <c2> --data-c1 <c1> --data-c1t <c1t> --seeds 1 --no-save   # smoke
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config, ranker, ranker_eval  # noqa: E402
from src.ranker_features import EVIDENCE_FEATURES, FEATURES, LIBAGG_FEATURES  # noqa: E402

TAU = 0.8
PARAMS = {"num_leaves": 63, "learning_rate": 0.03, "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1,
          "min_data_in_leaf": 40, "lambdarank_truncation_level": 30}
LIB_BINS = [0.0, 1e-9, 0.3, 0.5, 0.65, 0.8, 0.9, 1.01]


def seed_params(seed: int) -> dict:
    return {**PARAMS, "seed": seed, "bagging_seed": seed, "feature_fraction_seed": seed}


def load(directory: Path, cohorts, regime: str) -> pd.DataFrame | None:
    parts = [pd.read_parquet(directory / f"{c}.parquet") for c in cohorts if (directory / f"{c}.parquet").exists()]
    if not parts:
        return None
    frame = pd.concat(parts, ignore_index=True)
    frame["regime"] = regime
    return frame


def stack(frames) -> pd.DataFrame:
    """Concatenate tables with globally unique, contiguous group ids."""
    out, offset = [], 0
    for f in frames:
        f = f.copy()
        codes, _ = pd.factorize(f["group"])
        f["group"] = codes + offset
        offset += codes.max() + 1
        out.append(f)
    return pd.concat(out, ignore_index=True)


def add_weights(frame: pd.DataFrame, c1_share: float) -> pd.DataFrame:
    """Per-row weight constant within a group: total Class-1 weight / total weight = c1_share."""
    groups = frame.groupby("group")["regime"].first()
    is_c1 = groups.str.startswith("class1")
    n1, n2 = int(is_c1.sum()), int((~is_c1).sum())
    w1 = c1_share / (1 - c1_share) * n2 / max(n1, 1)
    frame["w"] = frame["group"].map(pd.Series(np.where(is_c1, w1, 1.0), index=groups.index)).to_numpy()
    return frame


def keyed(frame, rr):
    md = frame.groupby("group")[["molecule", "draw", "regime"]].first().reindex(rr.index)
    return pd.DataFrame({"rr": rr.to_numpy(), "molecule": md["molecule"].to_numpy(), "regime": md["regime"].to_numpy()})


def delta(model: pd.DataFrame, base: pd.DataFrame, label: str) -> dict:
    a = model.groupby("molecule")["rr"].mean()
    b = base.groupby("molecule")["rr"].mean()
    return {"slice": label, **ranker_eval.paired_delta(a, b), "base_mrr": float(b.mean())}


def oof(frame, folds, features, seeds, log):
    fold = frame["molecule"].map(folds).to_numpy()
    scores = np.zeros(len(frame))
    iters = []
    n = max(folds.values()) + 1
    for k in range(n):
        v = (k + 1) % n
        tr, va, te = (fold != k) & (fold != v), fold == v, fold == k
        ms = [ranker.train(frame[tr], features, valid=frame[va], params=seed_params(s), weight_col="w") for s in seeds]
        iters += [int(m.best_iteration) for m in ms]
        scores[te] = np.mean([ranker.predict(m, frame[te]) for m in ms], axis=0)
        log(f"fold {k}: iterations {iters[-len(seeds):]}")
    return scores, iters


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gf")
    parser.add_argument("--data-c1", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gf_c1")
    parser.add_argument("--data-c1t", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gf_c1t")
    parser.add_argument("--c1-share", type=float, default=16 / 61, help="Class-1 share of total group weight (16:45)")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--tag", default="", help="suffix of the results dir (sensitivity runs)")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)  # noqa: E731
    features = list(FEATURES + EVIDENCE_FEATURES + LIBAGG_FEATURES)
    seeds = list(range(args.seeds))
    out = args.data / f"results{args.tag}"
    out.mkdir(parents=True, exist_ok=True)

    parts = [load(args.data, ("tuning", "report_b", "internal_val_np"), "class2"),
             load(args.data_c1, ("tuning", "internal_val_np"), "class1_np"),
             load(args.data_c1t, ("class1_tims",), "class1_tims")]
    frame = add_weights(stack([p for p in parts if p is not None]), args.c1_share)
    folds = ranker_eval.assign_folds(frame["molecule"])
    log(f"{len(frame):,} rows, {frame['group'].nunique():,} groups, {len(folds):,} molecules; "
        f"groups per regime {frame.groupby('regime')['group'].nunique().to_dict()}")

    formula = frame["formula_score"].to_numpy(np.float64)
    rr_formula = ranker_eval.group_rr(frame, formula, TAU)
    rr_free_formula = ranker_eval.group_rr(frame, formula, TAU, free=True)
    has_gated = frame.groupby("group")["gated"].any().reindex(rr_formula.index).to_numpy()
    differing = (rr_formula - rr_free_formula).abs().gt(1e-12).to_numpy()
    plumbing = {"groups": int(len(rr_formula)), "differing_without_gated": int((differing & ~has_gated).sum()),
                "differing_with_gated": int((differing & has_gated).sum())}
    (out / "plumbing.json").write_text(json.dumps(plumbing))
    log(f"plumbing: {plumbing} (differing_without_gated must be 0)")

    scores, iters = oof(frame, folds, features, seeds, log)
    model_rr = keyed(frame, ranker_eval.group_rr(frame, scores, TAU, free=True))
    base_rr = keyed(frame, rr_formula)
    rows = [delta(model_rr, base_rr, "all")]
    for regime in ("class2", "class1_np", "class1_tims"):
        sel = model_rr["regime"] == regime
        if sel.any():
            rows.append(delta(model_rr[sel], base_rr[sel], regime))
    regimes = pd.DataFrame(rows)
    regimes.to_csv(out / "regimes.csv", index=False)
    log("regimes (OOF ranker - formula):\n" + regimes.round(4).to_string(index=False))

    c1t = (frame["regime"] == "class1_tims").to_numpy()
    resp = pd.DataFrame({"score": scores[c1t], "lib": frame.loc[c1t, "lib"].to_numpy(),
                         "max_lib": frame.loc[c1t, "max_lib"].to_numpy()})
    resp["lib_bin"] = pd.cut(resp["lib"], LIB_BINS, right=False)
    resp["max_lib_bin"] = pd.cut(resp["max_lib"], [0, 0.5, 0.8, 1.01], right=False)
    table = resp.groupby(["max_lib_bin", "lib_bin"], observed=True)["score"].agg(["mean", "size"]).reset_index()
    table.to_csv(out / "lib_response.csv", index=False)

    rounds = max(1, int(np.median(iters)))
    final = [ranker.train(frame, features, num_boost_round=rounds, params=seed_params(s), weight_col="w") for s in seeds]
    log(f"final bag: {len(final)} x {rounds} rounds")
    ra_rows = []
    for label, directory in (("A2 (class 2)", args.data), ("A1 (class 1)", args.data_c1)):
        ra = load(directory, ("report_a",), "report_a")
        if ra is None:
            continue
        s = np.mean([ranker.predict(m, ra) for m in final], axis=0)
        gr = ranker_eval.group_rr(ra, s, TAU, free=True)
        m_rr = keyed(ra, gr)
        b_rr = keyed(ra, ranker_eval.group_rr(ra, ra["formula_score"].to_numpy(np.float64), TAU))
        top_lib = {}
        for g, part in ra.groupby("group", sort=False):
            order = ranker.order_candidates(part["formula_score"].to_numpy(), part["lib"].to_numpy(), TAU,
                                            part["mass_error_da"].to_numpy())
            top_lib[g] = part["lib"].to_numpy()[order[0]] > 0
        libhit = pd.Series(top_lib).reindex(gr.index).to_numpy(bool)  # aligned with m_rr / b_rr rows
        ra_rows.append(delta(m_rr, b_rr, label))
        ra_rows.append(delta(m_rr[libhit], b_rr[libhit], f"{label}, formula top-1 has a library hit"))
        ra_rows.append(delta(m_rr[~libhit], b_rr[~libhit], f"{label}, no library hit at top-1"))
    report = pd.DataFrame(ra_rows)
    report.to_csv(out / "report_a.csv", index=False)
    log("report A (single look):\n" + report.round(4).to_string(index=False))

    reg = regimes.set_index("slice")
    a1 = report.set_index("slice")["mean"].get("A1 (class 1)", np.nan)
    verdict = {"plumbing": plumbing["differing_without_gated"] == 0,
               "class1_tims_ok": bool(reg.loc["class1_tims", "mean"] >= -0.005) if "class1_tims" in reg.index else False,
               "class2_gain": bool(reg.loc["class2", "ci_low"] > 0) if "class2" in reg.index else False,
               "a1_ok": bool(a1 >= -0.005)}
    verdict["submit"] = all(verdict.values())
    log(f"filters: {verdict}")

    if not args.no_save:
        sample = load(args.data, ("report_a",), "report_a").head(500)
        for s, m in zip(seeds, final):
            path = ROOT / "models/ranker" / f"ranker_gatefree_s{s}.txt"
            ranker.save(m, path)
            check = sample[features].copy()
            check["expected"] = ranker.predict(ranker.load(path), sample)
            check.to_parquet(path.with_name(path.stem + "_check.parquet"), index=False)
        log(f"saved {len(final)} models + self-checks to models/ranker/")
    (out / "run.json").write_text(json.dumps({"features": features, "seeds": seeds, "rounds": rounds,
                                              "c1_share": args.c1_share, "cv_iterations": iters,
                                              "filters": verdict, "seconds": round(time.time() - t0)}))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Tests + smoke**

Run: `$PY -m pytest tests/test_ranker.py -q` → PASS.
Smoke: `$PY scripts/train_ranker_gatefree.py --data $SCR/gf_c2 --data-c1 $SCR/gf_c1 --data-c1t $SCR/gf_c1t --seeds 1 --no-save` → runs end to end; `plumbing.differing_without_gated == 0`; all CSVs written (numbers meaningless at this size).

- [ ] **Step 5: Commit**

```bash
git add src/ranker.py scripts/train_ranker_gatefree.py tests/test_ranker.py
git commit -m "train_ranker_gatefree: regime-weighted OOF (16:45), per-regime filters, library response, report A split, seed bag"
```

---

### Task 8: Real training run and the decision

**Files:** `docs/decision-log.md`, ledger.

- [ ] **Step 1:** `$PY scripts/train_ranker_gatefree.py > $SCR/train_gf.log 2>&1` (background; ~1-2 h CPU).
- [ ] **Step 2:** Read `results/run.json` filters. If `submit` is false because of filter 3 or 5, run once each `--c1-share 0.333 --tag _1to2 --no-save` and `--c1-share 0.2 --tag _1to4 --no-save`; if one passes all filters, retrain that weight with saving (`--c1-share X`). If none passes: stop, record the negative in the decision log (section 3 chronology + section 4 discarded with the reopen condition), report to the user, no submission.
- [ ] **Step 3:** Record the per-regime table, library response (is it non-decreasing in `lib` within each `max_lib` bin? report, not a gate) and report A split in `docs/decision-log.md`; commit.

---

### Task 9: Submission path check, Kaggle staging, pre-registration

**Files:**
- Modify: `kaggle/fpnet_submission/fpnet_submission.py` (`RANKER`)
- Modify: `docs/decision-log.md`

- [ ] **Step 1: Submission-path equivalence on real data (report A, Class 2).** Extend the existing `scripts/diag_submission_path.py` pattern: run `submission.build_channel2_submission(..., ranker_path=[models/ranker/ranker_gatefree_s{0..4}.txt], held_out=frozenset(report_a))` on report A's queries and compare its per-molecule RR with the table-path final-bag RR on report A Class 2 (`results/report_a.csv`, A2 all). Expected: same within ±0.01 (the tautomer-key effect seen 2026-09-30 explains small differences; investigate anything larger before staging).
- [ ] **Step 2: Stage.** Copy the 5 models + `_check.parquet` files to a staging dir for `alherma7/casmi2026-ranker` and version it; re-version `alherma7/casmi2026-src` from this branch (it now carries `library_features.py` and the libagg path). Kernel file: `RANKER = [f"ranker_gatefree_s{i}.txt" for i in range(5)]`, `RUN = "r1r2"`; push the kernel (it is still v20 = bag4 on Kaggle). Share the kernel URL; wait for COMPLETE; download the output and verify the log line `ranker self-check ok for 5 model(s)` and 400 rows.
- [ ] **Step 3: Pre-register** in `docs/decision-log.md`: expected LB (centre = 0.317 + 0.5 × the OOF `all` delta weighted to the test mix, range ± 0.02), the adoption rule LB ≥ 0.325, and the fallback (`RANKER = None`). Commit.
- [ ] **Step 4: Ask the user for the submission OK** with the command
  `kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra -k alherma7/casmi2026-fpnet-submission -f submission.csv -v <N> -m "gate-free ranker (libagg, 16:45), 5-seed bag"`.
- [ ] **Step 5: After the score:** adopt (≥ 0.325) or revert the kernel file to `RANKER = None`; record in the decision log and README; finishing-a-development-branch.
