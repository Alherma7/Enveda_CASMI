# Channel 1 (Library Match) + Tier-Simulation Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

## AMENDMENT 2026-09-21 — supersedes any conflicting text below (read this first)

Source: EDA notebook `notebooks/01_eda.ipynb` sections 7-11 and an independent audit whose key claims were
re-verified against the data. Where this amendment conflicts with a Global Constraint or a Task below,
**this amendment wins**; tasks not mentioned here are unchanged.

1. **Scope: two levels, not three.** Channel 1 is a library match, so a held-out molecule whose spectra are all
   removed cannot be retrieved: tier2_sim and tier3_sim score ~0 by construction (Task 9 already says so).
   Report **tier1_sim** (a reference spectrum from an independent source remains) versus **no reference**.
   Do NOT run a `forced_tier3_fraction` sweep; keep `label_tiers` and `forced_tier3_fraction` (default 0.0) in
   code, unused. Tier 2/3, the candidate pool (PubChem or COCONUT; +-10 ppm windows have a median of 5,839
   unique 2D candidates, `data/processed/pubchem_window_sizes.parquet`) and the class-mix reweighting belong to
   the database-retrieval channel plan. **Never cite a pooled MRR of a tier-1-only cohort as a leaderboard
   estimate**; keep the regression constraint below (0.152 -> 0.145).
2. **Evaluation sets (report-only unless stated).**
   (a) *Primary:* `enveda-np-examples` spectra (250 molecules, timsTOF) as queries. Remove from the reference
   ONLY np-examples' own spectra and keep the other libraries' spectra of the same molecules (no other library
   holds copies of them: 0 of 483 pairs with cosine >= 0.99). Report with and without its 35/80 eV single-energy
   rows (20.8%, no equivalent elsewhere). It measures Class 1 only, optimistically ("deliberately common"
   compounds). Standard error at n=250 is about +-0.025: never tune parameters on it.
   (b) *CASMI 2017, use B:* the 149 molecules already in the train (structures stay in the reference; precursor
   from PEPMASS or the MS1 base peak; adduct inferred). n=149, about +-0.033, report-only. Use A is dropped
   (only 21 new molecules).
   (c) *Support set:* the large cohort {riken, massbank, mona, msdial} with near-duplicates collapsed (rule 3);
   `gnps` only as a sensitivity analysis (repeat with and without it).
3. **Near-duplicate rule (metric-free, so the entropy-vs-cosine comparison is not biased).** Two spectra of the
   same molecule and adduct from different libraries are near-duplicates if the collision-energy difference is
   <= 10 eV (or unknown in both), both have >= 7 peaks, and either (a) same number of peaks, m/z within 0.0006 Da
   and intensities within 0.002, or (b) all peaks of the shorter are in the longer (2 mDa), their intensities agree
   within 0.02, and the longer has <= 10% extra intensity outside them. Keep the member with more peaks. For every
   query, remove its near-duplicates from the reference. Report how much tier 1 of the cohort drops (80.7% today):
   with the rule (lower bound of the inflation) and with cosine >= 0.99 (sensitivity). The rule is conservative
   (it missed 122 of 807 pairs with cosine >= 0.99). Evidence: notebook 11.1.
4. **Splits.** inchikey14-disjoint is necessary but not sufficient (29.5% of held-out tier-2 molecules have an
   analog with Tanimoto > 0.85, notebook 11.2). For anything beyond Channel 1, cluster by structure similarity
   (single linkage, Tanimoto >= 0.85) and hold out whole clusters.
5. **Power.** The standard error of an MRR is about 0.40/sqrt(n) (assumption; replace with the measured value):
   n=250 +-0.025, n=149 +-0.033, n=1,900 +-0.009. The project noise floor is 0.006, so no set below ~4,400
   molecules can arbitrate a 0.006 difference; small sets inform only.
6. **Preprocessing (Tasks 2 and 7).** `clean_spectrum` receives `precursor_mz` and drops peaks above precursor +
   2 Da (train). Intensity floor and minimum peak count are parameters chosen by MRR, never defaults; report MRR by
   base-peak-intensity tranche. Never filter or weight by the raw `precursor_error_ppm` column (it is wrong for
   `[M+CH2O2-H]-`: 50,785 rows in pluskal_ms2); recompute ppm from formula + adduct with a per-row tolerance from
   the decimals of `precursor_mz`. Recompute molecular formulas from SMILES (charged forms exist). The reference
   index (Task 7) carries `energy_known`, `documented_adduct` and the recomputed ppm, and supports a per-molecule
   spectra cap parameter.
7. **Reference vs query.** The cohort defines which molecules are QUERIED; the reference library is always the
   whole train minus the query's own spectra and its near-duplicates.

**Goal:** Build Channel 1 (direct library match via spectral similarity) end-to-end —
entropy-weighted similarity (reproducing the top-1 forum solution, sourced against Li et
al. 2021) plus a plain-cosine baseline (via `matchms`, per `data/dataset.txt`'s own
recommendation) — together with the Section 4.2 tier-simulation harness, and run the
first paired comparison answering the spec's own open question: *does entropy weighting
actually beat plain cosine on our harness?*

**Architecture — notebook-first, per this project's `structuring-ml-projects` skill
("Notebook → src/ graduation rule"):** every piece (peak cleaning, entropy similarity,
cosine similarity, tier labeling, library-pool assignment, candidate indexing, the
retrieval loop itself) is first built and run against real `train.parquet` data directly
in `notebooks/02_channel1_library_match.ipynb`, inspected for sane behavior on real
examples, and only then "graduated" into a tested `src/` module — never the reverse. A
piece stays in the notebook until it has (a) a named function with a docstring citing its
source, (b) been run against real data with an eyeballed sane result, (c) — for the final
retrieval comparison only — cleared the Section 4 paired gate, and (d) a unit test in
`tests/`. This plan produces four new focused `src/` modules exactly as before
(`similarity.py`, `tiersim.py`, `candidates.py`, `channel1.py`), but each is written
*after* its notebook prototype, not before.

**Tech Stack:** Existing `casmi2026` env (pandas, numpy, scikit-learn, RDKit 2026.03.3)
plus `matchms` (installed in Task 3) for the cosine-similarity baseline.

**Spec:** `docs/superpowers/specs/2026-09-17-casmi-molecule-id-design.md` (Sections 4.2,
4.4-4.10, 5's Channel 1 row). Builds on
`docs/superpowers/plans/2026-09-17-casmi-foundation.md`'s `src/config.py`, `src/data.py`,
`src/features.py`, `src/evaluate.py` — read those four files before starting; every task
below imports from them.

**Prerequisite:** `data/raw/train.parquet` must exist locally (gitignored, downloaded via
`kaggle competitions download`) before Task 1's first cell can run — this plan does
nothing until then.

## Global Constraints

- RDKit pinned to **2026.03.3** exactly (already enforced at import time by
  `src/evaluate.py`) — inherited, not re-implemented.
- All grouping/splitting uses `inchikey14`, never row-level or `spectrum_id`-level (spec
  Section 4.1) — `src/data.py::split_by_inchikey14` (already built) is the only split
  entry point.
- `RANDOM_STATE = 42` (`src/config.RANDOM_STATE`) for every stochastic operation.
- Every baseline-vs-candidate comparison is **paired** — same held-out molecule set for
  both arms — never independent unpaired arms (spec Section 4.4).
- MRR@25 is reported **per simulated tier, not only pooled** (spec Section 4.2).
- The tier-simulation heuristic's own validity must be spot-checked before being trusted
  to drive per-tier decisions (spec Section 4.2). The check is that tier1_sim's share
  equals the cross-library-overlap share **within the evaluation cohort** (tier1_sim
  eligibility *is* that condition), not that the tier split matches a forum estimate of
  the test mix — see the next two bullets for why.
- Competition data (`data/raw/`, `data/processed/`) is never committed (already
  gitignored).
- **Candidate pool and evaluation cohort: SUPERSEDED by the amendment at the top of this plan.** (Previously: COCONUT as the pool and a 5-library natural-product cohort, both replaced; see notebook sections 10-11.)
- **Never match the tier balance to a class-mix estimate.** The ~16/45/39% and
  ~10-15/45-55/30-40% class mixes come from leaderboard probing, not from the host (the
  forum poster's own arithmetic gives Class 2 ≈ 18%, not 45%). Report MRR@25 per tier,
  then reweight the per-tier means under several assumed mixes as a sensitivity range.
- **Never validate by `ingest_lib`.** All 250 `enveda-np-examples` structures also appear in
  other libraries (riken 246, gnps 233, mona 231, msdial 227, pluskal_ms2 224, massbank
  208), so holding that library out by name leaves exact library matches and inflates CV
  to ~0.33-0.37 against a public LB of ~0.15.
- **Holdout self-check (forum thread "Six variants, one plateau…", self-reported).** For any
  held-out set meant to mimic Class 2/3, hold out by `inchikey14` **across every library**
  (all of that structure's spectra removed from the reference library), then verify: run
  library search on the holdout and require **zero exact `inchikey14` self-matches**. Any
  self-match means every downstream number is inflated. tier2_sim/tier3_sim must pass this;
  tier1_sim is the deliberate exception (its other-library spectra stay).
- **Match the test's spectra-per-molecule when judging aggregation features.** Public test
  averages ~3.03 spectra/molecule; typical CV holdouts average 4.3-5.0, which inflates any
  cross-spectrum aggregation gain (one feature: +0.019 at CV counts vs +0.0065 count-matched).
  Resample holdout molecules to the test's count distribution, average >=5 draws (one draw is
  ~±0.011 MRR), report the sampler's realised mean next to 3.03, and never mix a full-count
  CV delta with a count-matched one when translating to an expected LB delta.
- **Noise floor: ~0.006 MRR@25.** Resubmitting the same notebook moves the LB ~0.006 (ranker
  seed); treat smaller differences — in CV or LB — as unmeasurable from one run.
- **Channel 1 must be gated for its effect on the whole pipeline, not only its own
  MRR.** A forum report says making library matching more aggressive lowered the LB
  (0.152 to 0.145) by degrading Class 2 ranking. This plan only gates entropy vs cosine
  inside Channel 1; how Channel 1 combines with the other channels needs its own gate in
  the plan that builds the ranker.
- **Notebook/src drift:** per the skill's own "Common mistakes" list, always restart the
  kernel and re-run from the top after a `src/` module changes underneath a notebook that
  imports it — a stale in-memory function is a silent correctness bug.

---

## Task 1: Real-Data Prototyping Sample

**Files:**
- Create: `notebooks/02_channel1_library_match.ipynb`

**Interfaces:**
- Consumes: `config.TRAIN_PARQUET`, `data.load_raw_data`.
- Produces: a small, realistic in-notebook sample (`sample_train`) that every later task's
  prototyping cells reuse — chosen so it already contains at least one multi-library
  structure (tier1_sim material) and at least one single-library structure, rather than a
  purely random slice that might miss both cases.

- [x] **Step 1: Load real data and pick a realistic prototyping sample**

Cell 1 (code):
```python
import numpy as np
import pandas as pd

from src import config, data

train = data.load_raw_data(config.TRAIN_PARQUET)
print(f"train: {train.shape}")
```

Cell 2 (markdown): "**What we're doing:** every piece of Channel 1 gets prototyped
against a small, realistic sample before it's written into `src/` — not synthetic
fixtures. Pick a sample that already contains the two cases the tier-simulation harness
(Task 5-6) needs to demonstrate: a structure measured by more than one `ingest_lib`
(tier1_sim material) and one measured by exactly one (tier2/3_sim material)."

Cell 3 (code):
```python
coconut = pd.read_csv(
    config.DATA_RAW_DIR / "coconut" / "coconut_csv_lite-09-2026.csv",
    usecols=["standard_inchi_key"],
)
coconut_inchikey14 = set(coconut["standard_inchi_key"].dropna().str.split("-").str[0])

NP_LIBS = ["riken", "gnps", "massbank", "mona", "msdial"]

lib_counts = train.groupby("inchikey14")["ingest_lib"].nunique()
np_keys = set(train.loc[train["ingest_lib"].isin(NP_LIBS), "inchikey14"])
multi_lib_example = next(k for k in lib_counts[lib_counts > 1].index if k in np_keys)
# single-library, natural-product library, present in COCONUT -> tier2_sim material
single_lib_example = next(
    k for k in lib_counts[lib_counts == 1].index if k in np_keys and k in coconut_inchikey14
)

rng = np.random.default_rng(config.RANDOM_STATE)
other_structures = rng.choice(
    sorted(np_keys - {multi_lib_example, single_lib_example}),
    size=48, replace=False,
)
sample_inchikeys = list(other_structures) + [multi_lib_example, single_lib_example]
sample_train = train[train["inchikey14"].isin(sample_inchikeys)].reset_index(drop=True)

print(f"sample_train: {sample_train.shape}, structures: {sample_train['inchikey14'].nunique()}")
print(f"multi-library example: {multi_lib_example} ({lib_counts[multi_lib_example]} libraries)")
print(f"single-library example: {single_lib_example}")
```

- [x] **Step 2: Commit the notebook skeleton**

```bash
git add notebooks/02_channel1_library_match.ipynb
git commit -m "Start Channel 1 notebook: real-data prototyping sample"
```

---

## Task 2: Peak Cleaning — Prototype, Then Graduate

**Files:**
- Modify: `notebooks/02_channel1_library_match.ipynb`
- Create: `src/similarity.py`
- Test: `tests/test_similarity.py`

**Interfaces:**
- Consumes: `sample_train` (Task 1).
- Produces (once graduated): `similarity.clean_spectrum(mz: np.ndarray, intensities:
  np.ndarray, intensity_floor: float = 0.002, max_peaks: int = 256, intensity_power:
  float = 1.0, entropy_weight: bool = True) -> tuple[np.ndarray, np.ndarray]`. Every later
  task calls this before scoring a spectrum.

- [x] **Step 1: Prototype in the notebook against a real spectrum**

Cell 4 (markdown): "**What we're doing:** reproduce the top-1 forum solution's peak
cleaning (floor + top-K + optional entropy-adaptive reweighting) — sourced against Li et
al. 2021 and `discussion/SOLUTIONS/0-339-top-1-4-channel-transformer-analog-ensemble.ipynb`'s
`_clean` — and check it behaves sanely on a real, raw spectrum before trusting it
anywhere."

Cell 5 (code):
```python
def clean_spectrum(mz, intensities, intensity_floor=0.002, max_peaks=256, intensity_power=1.0, entropy_weight=True):
    mz = np.asarray(mz, dtype=np.float64)
    intensities = np.asarray(intensities, dtype=np.float64)
    if len(mz) == 0:
        return np.empty(0), np.empty(0)

    max_intensity = intensities.max()
    if max_intensity <= 0:
        return np.empty(0), np.empty(0)

    keep = intensities >= intensity_floor * max_intensity
    mz, intensities = mz[keep], intensities[keep]

    if len(mz) > max_peaks:
        keep_idx = np.argsort(intensities)[-max_peaks:]
        mz, intensities = mz[keep_idx], intensities[keep_idx]

    order = np.argsort(mz)
    mz, intensities = mz[order], intensities[order]

    weighted = intensities**intensity_power
    total = weighted.sum()
    if total <= 0:
        return np.empty(0), np.empty(0)
    probs = weighted / total

    if entropy_weight:
        nonzero = probs > 0
        spectral_entropy = float(-(probs[nonzero] * np.log(probs[nonzero])).sum())
        if spectral_entropy < 3.0:
            w = 0.25 + 0.25 * spectral_entropy
            probs = probs**w
            probs = probs / probs.sum()

    return mz, probs
```

Cell 6 (code):
```python
import matplotlib.pyplot as plt

example_row = sample_train[sample_train["inchikey14"] == multi_lib_example].iloc[0]
raw_mz, raw_it = np.asarray(example_row["ms2_mzs"]), np.asarray(example_row["ms2_normalized_intensities"])
clean_mz, clean_probs = clean_spectrum(raw_mz, raw_it)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].stem(raw_mz, raw_it, markerfmt=" ")
axes[0].set(title=f"Raw ({len(raw_mz)} peaks)", xlabel="m/z", ylabel="intensity")
axes[1].stem(clean_mz, clean_probs, markerfmt=" ")
axes[1].set(title=f"Cleaned ({len(clean_mz)} peaks)", xlabel="m/z", ylabel="probability")
plt.tight_layout()
plt.show()

print(f"cleaned probabilities sum to {clean_probs.sum():.6f}")
```

Cell 7 (markdown): "**Finding + what this means:** [record the peak-count drop and
whether the cleaned spectrum's shape still looks like a plausible fragmentation pattern
once run — a cleaned spectrum with 0 peaks, or one that discarded the base peak, signals
a bug before this function ever reaches `src/`.]"

- [x] **Step 2: Graduate to `src/similarity.py`**

Move the function from Cell 5 verbatim into `src/similarity.py`, adding the module
docstring and function docstring below (this is the same code — the notebook cell already
proved it runs sanely on real data; graduating adds the citation and makes it importable):

```python
"""Spectral peak cleaning and similarity scoring.

Peak cleaning and the entropy-weighted similarity metric reproduce the
public top-1 CASMI 2026 forum solution's approach
(discussion/SOLUTIONS/0-339-top-1-4-channel-transformer-analog-ensemble.ipynb,
cell "Evidence Channels"), sourced against Li et al. 2021 (spectral entropy
similarity, RESOURCES.md "Papers"). `cosine_similarity` (Task 4) is the
plain-cosine alternative named in `data/dataset.txt`'s "Other resources"
section, used to answer spec Section 5's Channel 1 open question: does
entropy weighting actually beat plain cosine on our harness? Prototyped
against real data in notebooks/02_channel1_library_match.ipynb before
graduating here (structuring-ml-projects skill's graduation rule).
"""
import numpy as np


def clean_spectrum(
    mz: np.ndarray,
    intensities: np.ndarray,
    intensity_floor: float = 0.002,
    max_peaks: int = 256,
    intensity_power: float = 1.0,
    entropy_weight: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Floor + top-K peak selection, then convert intensities to a
    probability distribution (`intensity ** intensity_power`, normalized).

    If `entropy_weight`, spectra whose raw spectral entropy is below 3.0
    nats (dominated by one or a few peaks) get their probabilities
    reweighted by `p ** (0.25 + 0.25 * entropy)` before renormalizing —
    pulls weight toward minor peaks for low-information spectra, matching
    the top-1 solution's `ENT_WEIGHT` behavior.

    Returns `(mz, probabilities)`, both sorted by ascending `mz`, with
    `probabilities.sum() == 1.0`. Returns two empty arrays if `mz` is
    empty or every intensity is non-positive.
    """
    mz = np.asarray(mz, dtype=np.float64)
    intensities = np.asarray(intensities, dtype=np.float64)
    if len(mz) == 0:
        return np.empty(0), np.empty(0)

    max_intensity = intensities.max()
    if max_intensity <= 0:
        return np.empty(0), np.empty(0)

    keep = intensities >= intensity_floor * max_intensity
    mz, intensities = mz[keep], intensities[keep]

    if len(mz) > max_peaks:
        keep_idx = np.argsort(intensities)[-max_peaks:]
        mz, intensities = mz[keep_idx], intensities[keep_idx]

    order = np.argsort(mz)
    mz, intensities = mz[order], intensities[order]

    weighted = intensities**intensity_power
    total = weighted.sum()
    if total <= 0:
        return np.empty(0), np.empty(0)
    probs = weighted / total

    if entropy_weight:
        nonzero = probs > 0
        spectral_entropy = float(-(probs[nonzero] * np.log(probs[nonzero])).sum())
        if spectral_entropy < 3.0:
            w = 0.25 + 0.25 * spectral_entropy
            probs = probs**w
            probs = probs / probs.sum()

    return mz, probs
```

- [x] **Step 3: Write the unit test (known inputs, per the skill's step 5 — plumbing, not model quality)**

```python
# tests/test_similarity.py
import numpy as np
import pytest

from src import similarity


def test_clean_spectrum_drops_peaks_below_intensity_floor():
    mz = np.array([100.0, 200.0, 300.0])
    intensities = np.array([1000.0, 5.0, 500.0])  # 200 is 0.5% of max, below 1% floor

    out_mz, out_probs = similarity.clean_spectrum(
        mz, intensities, intensity_floor=0.01, entropy_weight=False
    )

    assert list(out_mz) == [100.0, 300.0]


def test_clean_spectrum_keeps_only_the_max_peaks_most_intense():
    mz = np.array([100.0, 200.0, 300.0, 400.0])
    intensities = np.array([10.0, 40.0, 30.0, 20.0])

    out_mz, _ = similarity.clean_spectrum(
        mz, intensities, intensity_floor=0.0, max_peaks=2, entropy_weight=False
    )

    assert list(out_mz) == [200.0, 300.0]  # the two most intense, sorted by mz


def test_clean_spectrum_returns_mz_sorted_ascending():
    mz = np.array([300.0, 100.0, 200.0])
    intensities = np.array([1.0, 1.0, 1.0])

    out_mz, _ = similarity.clean_spectrum(mz, intensities, intensity_floor=0.0, entropy_weight=False)

    assert list(out_mz) == [100.0, 200.0, 300.0]


def test_clean_spectrum_probabilities_sum_to_one():
    mz = np.array([100.0, 200.0, 300.0])
    intensities = np.array([5.0, 20.0, 3.0])

    _, probs = similarity.clean_spectrum(mz, intensities, intensity_floor=0.0, entropy_weight=False)

    assert probs.sum() == pytest.approx(1.0)


def test_clean_spectrum_returns_empty_arrays_for_empty_input():
    out_mz, out_probs = similarity.clean_spectrum(np.array([]), np.array([]))
    assert len(out_mz) == 0
    assert len(out_probs) == 0


def test_clean_spectrum_entropy_weighting_flattens_a_dominated_spectrum():
    mz = np.array([100.0, 200.0, 300.0])
    intensities = np.array([100.0, 1.0, 1.0])

    _, unweighted = similarity.clean_spectrum(mz, intensities, intensity_floor=0.0, entropy_weight=False)
    _, weighted = similarity.clean_spectrum(mz, intensities, intensity_floor=0.0, entropy_weight=True)

    assert unweighted[0] == pytest.approx(0.9804, abs=1e-3)
    assert weighted[0] == pytest.approx(0.6423, abs=1e-3)
    assert weighted[0] < unweighted[0]
    assert weighted.sum() == pytest.approx(1.0)


def test_clean_spectrum_entropy_weighting_leaves_high_entropy_spectra_unchanged():
    mz = np.arange(100.0, 100.0 + 25.0)  # 25 flat peaks -> entropy ~= ln(25) ~= 3.22
    intensities = np.ones(25)

    _, unweighted = similarity.clean_spectrum(mz, intensities, intensity_floor=0.0, entropy_weight=False)
    _, weighted = similarity.clean_spectrum(mz, intensities, intensity_floor=0.0, entropy_weight=True)

    np.testing.assert_allclose(weighted, unweighted)
```

- [x] **Step 4: Run the test**

Run: `pytest tests/test_similarity.py -v`
Expected: 7 passed.

- [x] **Step 5: Commit notebook + src + test together**

```bash
git add notebooks/02_channel1_library_match.ipynb src/similarity.py tests/test_similarity.py
git commit -m "Prototype+graduate src.similarity.clean_spectrum (top-1 peak cleaning)"
```

---

## Task 3: Entropy Similarity — Prototype, Then Graduate

**Files:**
- Modify: `notebooks/02_channel1_library_match.ipynb`, `src/similarity.py`, `tests/test_similarity.py`

**Interfaces:**
- Consumes: `clean_spectrum` (Task 2).
- Produces: `similarity.entropy_similarity(query_mz: np.ndarray, query_probs: np.ndarray,
  ref_mz: np.ndarray, ref_probs: np.ndarray, tolerance: float = 0.01) -> float`.

- [x] **Step 1: Prototype in the notebook — check it actually separates same-structure from different-structure spectra**

Cell 8 (markdown): "**What we're doing:** the whole point of a similarity metric is to
score a same-structure pair higher than a different-structure pair. Prototype
`entropy_similarity` and check that directly on real data before trusting it: score the
multi-library example's two spectra (same structure, different `ingest_lib`) against each
other, and against a handful of unrelated structures' spectra."

Cell 9 (code):
```python
def _entropy(probs):
    nonzero = probs > 0
    return float(-(probs[nonzero] * np.log(probs[nonzero])).sum())


def entropy_similarity(query_mz, query_probs, ref_mz, ref_probs, tolerance=0.01):
    query_mz = np.asarray(query_mz, dtype=np.float64)
    query_probs = np.asarray(query_probs, dtype=np.float64)
    ref_mz = np.asarray(ref_mz, dtype=np.float64)
    ref_probs = np.asarray(ref_probs, dtype=np.float64)
    if len(query_mz) == 0 or len(ref_mz) == 0:
        return 0.0

    s_query = _entropy(query_probs)
    s_ref = _entropy(ref_probs)

    merged = []
    i = j = 0
    while i < len(query_mz) and j < len(ref_mz):
        diff = query_mz[i] - ref_mz[j]
        if diff < -tolerance:
            merged.append(query_probs[i]); i += 1
        elif diff > tolerance:
            merged.append(ref_probs[j]); j += 1
        else:
            merged.append(query_probs[i] + ref_probs[j]); i += 1; j += 1
    merged.extend(query_probs[i:])
    merged.extend(ref_probs[j:])

    merged_arr = np.asarray(merged, dtype=np.float64)
    total = merged_arr.sum()
    if total <= 0:
        return 0.0
    merged_probs = merged_arr / total
    s_merged = _entropy(merged_probs)

    return 1.0 - (2.0 * s_merged - s_query - s_ref) / np.log(4.0)
```

Cell 10 (code):
```python
multi_lib_rows = sample_train[sample_train["inchikey14"] == multi_lib_example]
spec_a = clean_spectrum(multi_lib_rows.iloc[0]["ms2_mzs"], multi_lib_rows.iloc[0]["ms2_normalized_intensities"])
spec_b = clean_spectrum(multi_lib_rows.iloc[1]["ms2_mzs"], multi_lib_rows.iloc[1]["ms2_normalized_intensities"])
same_structure_score = entropy_similarity(*spec_a, *spec_b)

other_rows = sample_train[~sample_train["inchikey14"].isin([multi_lib_example])].sample(10, random_state=config.RANDOM_STATE)
different_structure_scores = [
    entropy_similarity(*spec_a, *clean_spectrum(r["ms2_mzs"], r["ms2_normalized_intensities"]))
    for _, r in other_rows.iterrows()
]

print(f"same-structure (different library) score: {same_structure_score:.4f}")
print(f"different-structure scores: min={min(different_structure_scores):.4f}, "
      f"max={max(different_structure_scores):.4f}, mean={np.mean(different_structure_scores):.4f}")
```

Cell 11 (markdown): "**Finding + what this means:** [record whether the same-structure
score is clearly higher than the different-structure distribution once run — if it isn't,
either the adducts/collision energies of the two `multi_lib_example` spectra are too
different for direct comparison (worth checking `adduct`/`collision_energy_ev` for both
rows), or the metric itself has a bug. Either way, this is a real signal-quality check to
resolve before graduating.]"

- [x] **Step 2: Graduate to `src/similarity.py`**

Append `_entropy` and `entropy_similarity` (verbatim from Cell 9) to `src/similarity.py`,
with this docstring on `entropy_similarity`:

```python
def entropy_similarity(
    query_mz: np.ndarray,
    query_probs: np.ndarray,
    ref_mz: np.ndarray,
    ref_probs: np.ndarray,
    tolerance: float = 0.01,
) -> float:
    """Spectral-entropy similarity between two already-cleaned spectra
    (`clean_spectrum` output), matching the top-1 forum solution's
    `entropy_sim` and sourced against Li et al. 2021's entropy-similarity
    formula: merge peaks within `tolerance` Da (summing aligned
    intensities), then
    `1 - (2*S_merged - S_query - S_ref) / ln(4)`, where `S` is Shannon
    entropy of each (re-normalized) probability distribution. Returns 0.0
    if either spectrum has no peaks. Prototyped in
    notebooks/02_channel1_library_match.ipynb against a real cross-library
    same-structure pair before graduating here.
    """
```

- [x] **Step 3: Write the unit test**

```python
# append to tests/test_similarity.py
import numpy as np
import pytest

from src import similarity  # already imported above; re-listed for clarity


def test_entropy_similarity_is_one_for_identical_spectra():
    mz = np.array([100.0, 200.0])
    probs = np.array([0.5, 0.5])

    score = similarity.entropy_similarity(mz, probs, mz, probs)

    assert score == pytest.approx(1.0, abs=1e-9)


def test_entropy_similarity_is_zero_for_completely_disjoint_spectra():
    query_mz, query_probs = np.array([100.0]), np.array([1.0])
    ref_mz, ref_probs = np.array([500.0]), np.array([1.0])

    score = similarity.entropy_similarity(query_mz, query_probs, ref_mz, ref_probs)

    assert score == pytest.approx(0.0, abs=1e-9)


def test_entropy_similarity_respects_mz_tolerance():
    query_mz, query_probs = np.array([100.0]), np.array([1.0])
    ref_mz, ref_probs = np.array([100.005]), np.array([1.0])

    close_tol = similarity.entropy_similarity(query_mz, query_probs, ref_mz, ref_probs, tolerance=0.01)
    tight_tol = similarity.entropy_similarity(query_mz, query_probs, ref_mz, ref_probs, tolerance=0.001)

    assert close_tol == pytest.approx(1.0, abs=1e-9)
    assert tight_tol == pytest.approx(0.0, abs=1e-9)


def test_entropy_similarity_returns_zero_for_empty_input():
    assert similarity.entropy_similarity(np.array([]), np.array([]), np.array([100.0]), np.array([1.0])) == 0.0
    assert similarity.entropy_similarity(np.array([100.0]), np.array([1.0]), np.array([]), np.array([])) == 0.0


def test_entropy_similarity_is_symmetric():
    a_mz, a_probs = np.array([100.0, 150.0]), np.array([0.7, 0.3])
    b_mz, b_probs = np.array([100.0, 200.0]), np.array([0.4, 0.6])

    forward = similarity.entropy_similarity(a_mz, a_probs, b_mz, b_probs)
    backward = similarity.entropy_similarity(b_mz, b_probs, a_mz, a_probs)

    assert forward == pytest.approx(backward)
```

- [x] **Step 4: Run the test**

Run: `pytest tests/test_similarity.py -v`
Expected: 12 passed.

- [x] **Step 5: Commit**

```bash
git add notebooks/02_channel1_library_match.ipynb src/similarity.py tests/test_similarity.py
git commit -m "Prototype+graduate src.similarity.entropy_similarity (Li et al. 2021)"
```

---

## Task 4: Cosine Similarity via `matchms` — Prototype, Then Graduate

**Files:**
- Modify: `notebooks/02_channel1_library_match.ipynb`, `src/similarity.py`, `tests/test_similarity.py`, `environment.yml`

**Interfaces:**
- Consumes: `matchms` (installed this task).
- Produces: `similarity.cosine_similarity(query_mz: np.ndarray, query_probs: np.ndarray,
  ref_mz: np.ndarray, ref_probs: np.ndarray, tolerance: float = 0.01) -> float` — the
  baseline arm for Channel 1's Section 5 open question.

- [x] **Step 1: Install `matchms`**

Run: `conda run -n casmi2026 pip install matchms`
(Per this project's memory: local conda cannot resolve conda-forge's `__win` virtual
package — install via `pip`, matching how `torch`/`kaggle` were already installed.)

Add to `environment.yml`'s `pip:` list:
```yaml
  - pip:
      - kaggle
      - matchms
      # torch: ...
```

- [x] **Step 2: Prototype in the notebook — same sanity check as Task 3, different metric**

Cell 12 (code):
```python
from matchms import Spectrum
from matchms.similarity import CosineGreedy


def cosine_similarity(query_mz, query_probs, ref_mz, ref_probs, tolerance=0.01):
    query_mz = np.asarray(query_mz, dtype=np.float64)
    ref_mz = np.asarray(ref_mz, dtype=np.float64)
    if len(query_mz) == 0 or len(ref_mz) == 0:
        return 0.0
    query_spectrum = Spectrum(mz=query_mz, intensities=np.asarray(query_probs, dtype=np.float64), metadata={})
    ref_spectrum = Spectrum(mz=ref_mz, intensities=np.asarray(ref_probs, dtype=np.float64), metadata={})
    result = CosineGreedy(tolerance=tolerance).pair(ref_spectrum, query_spectrum)
    return float(result["score"])
```

Cell 13 (code):
```python
spec_a_cos = clean_spectrum(multi_lib_rows.iloc[0]["ms2_mzs"], multi_lib_rows.iloc[0]["ms2_normalized_intensities"], entropy_weight=False)
spec_b_cos = clean_spectrum(multi_lib_rows.iloc[1]["ms2_mzs"], multi_lib_rows.iloc[1]["ms2_normalized_intensities"], entropy_weight=False)
same_structure_cosine = cosine_similarity(*spec_a_cos, *spec_b_cos)

different_structure_cosine = [
    cosine_similarity(*spec_a_cos, *clean_spectrum(r["ms2_mzs"], r["ms2_normalized_intensities"], entropy_weight=False))
    for _, r in other_rows.iterrows()
]

print(f"same-structure cosine: {same_structure_cosine:.4f}")
print(f"different-structure cosine: min={min(different_structure_cosine):.4f}, "
      f"max={max(different_structure_cosine):.4f}, mean={np.mean(different_structure_cosine):.4f}")
```

Cell 14 (markdown): "**Finding + what this means:** [record whether cosine also
separates same- vs different-structure pairs on this example, and how its same-structure
score compares to entropy_similarity's (Task 3) on the identical pair — an early,
informal read on the Section 5 open question, to be settled properly by the full paired
gate in Task 9, not decided here.]"

- [x] **Step 3: Graduate to `src/similarity.py`**

Append (verbatim) to `src/similarity.py`:

```python
from matchms import Spectrum
from matchms.similarity import CosineGreedy


def cosine_similarity(
    query_mz: np.ndarray,
    query_probs: np.ndarray,
    ref_mz: np.ndarray,
    ref_probs: np.ndarray,
    tolerance: float = 0.01,
) -> float:
    """Plain cosine similarity between two already-cleaned spectra, via
    `matchms.similarity.CosineGreedy` — the plain-cosine baseline named in
    `data/dataset.txt`'s "Other resources" section, used to answer spec
    Section 5's Channel 1 open question against `entropy_similarity`.
    Returns 0.0 if either spectrum has no peaks. Prototyped in
    notebooks/02_channel1_library_match.ipynb before graduating here.
    """
    query_mz = np.asarray(query_mz, dtype=np.float64)
    ref_mz = np.asarray(ref_mz, dtype=np.float64)
    if len(query_mz) == 0 or len(ref_mz) == 0:
        return 0.0

    query_spectrum = Spectrum(
        mz=query_mz, intensities=np.asarray(query_probs, dtype=np.float64), metadata={}
    )
    ref_spectrum = Spectrum(
        mz=ref_mz, intensities=np.asarray(ref_probs, dtype=np.float64), metadata={}
    )
    result = CosineGreedy(tolerance=tolerance).pair(ref_spectrum, query_spectrum)
    return float(result["score"])
```

- [x] **Step 4: Write the unit test**

```python
# append to tests/test_similarity.py
import numpy as np
import pytest

from src import similarity  # already imported above; re-listed for clarity


def test_cosine_similarity_is_one_for_identical_spectra():
    mz = np.array([100.0, 150.0, 200.0])
    probs = np.array([0.2, 0.5, 0.3])

    score = similarity.cosine_similarity(mz, probs, mz, probs)

    assert score == pytest.approx(1.0, abs=1e-6)


def test_cosine_similarity_is_near_zero_for_disjoint_spectra():
    query_mz, query_probs = np.array([100.0, 150.0]), np.array([0.5, 0.5])
    ref_mz, ref_probs = np.array([500.0, 550.0]), np.array([0.5, 0.5])

    score = similarity.cosine_similarity(query_mz, query_probs, ref_mz, ref_probs)

    assert score == pytest.approx(0.0, abs=1e-6)


def test_cosine_similarity_returns_zero_for_empty_input():
    assert similarity.cosine_similarity(np.array([]), np.array([]), np.array([100.0]), np.array([1.0])) == 0.0
    assert similarity.cosine_similarity(np.array([100.0]), np.array([1.0]), np.array([]), np.array([])) == 0.0
```

- [x] **Step 5: Run the test**

Run: `pytest tests/test_similarity.py -v`
Expected: 15 passed.

- [x] **Step 6: Commit**

```bash
git add notebooks/02_channel1_library_match.ipynb src/similarity.py tests/test_similarity.py environment.yml
git commit -m "Prototype+graduate src.similarity.cosine_similarity via matchms (baseline arm)"
```

---

## Task 5: Tier Labeling — Prototype, Then Graduate

**Files:**
- Modify: `notebooks/02_channel1_library_match.ipynb`
- Create: `src/tiersim.py`
- Test: `tests/test_tiersim.py`

**Interfaces:**
- Consumes: `sample_train` (Task 1), `config.RANDOM_STATE`.
- Produces: `tiersim.label_tiers(train_df: pd.DataFrame, held_out_inchikeys: set[str],
  candidate_pool_inchikeys: set[str], forced_tier3_fraction: float = 0.0, random_state:
  int = config.RANDOM_STATE) -> dict[str, str]`.

- [x] **Step 1: Prototype in the notebook — verify the known multi/single-library examples land where expected**

Cell 15 (markdown): "**What we're doing:** spec Section 4.2 defines tier1_sim as 'has
reference spectra remaining in the fold's library side.' Since `split_by_inchikey14`
groups ALL of a structure's spectra (across every library) onto one side of a fold, the
only way a held-out structure can still have a library-side reference is if it was
measured by *more than one* `ingest_lib` — one library's rows get deliberately reserved
as 'library' while the rest become the 'query'. Prototype `label_tiers` and check it
labels our two known examples (`multi_lib_example`, `single_lib_example`, from Task 1)
correctly before trusting it on the full held-out set."

Cell 16 (code):
```python
def label_tiers(train_df, held_out_inchikeys, candidate_pool_inchikeys, forced_tier3_fraction=0.0, random_state=config.RANDOM_STATE):
    lib_counts = train_df.groupby("inchikey14")["ingest_lib"].nunique()

    forced_tier3 = set()
    if forced_tier3_fraction > 0:
        eligible = sorted(
            key for key in held_out_inchikeys
            if key in candidate_pool_inchikeys and lib_counts.get(key, 0) <= 1
        )
        n_force = int(round(forced_tier3_fraction * len(eligible)))
        if n_force > 0:
            rng = np.random.default_rng(random_state)
            chosen = rng.choice(np.array(eligible, dtype=object), size=n_force, replace=False)
            forced_tier3 = set(chosen)

    tiers = {}
    for key in held_out_inchikeys:
        if key in forced_tier3:
            tiers[key] = "tier3_sim"
        elif lib_counts.get(key, 0) > 1:
            tiers[key] = "tier1_sim"
        elif key in candidate_pool_inchikeys:
            tiers[key] = "tier2_sim"
        else:
            tiers[key] = "tier3_sim"
    return tiers
```

Cell 17 (code):
```python
sample_tiers = label_tiers(sample_train, set(sample_inchikeys), coconut_inchikey14)

print(f"{multi_lib_example}: {sample_tiers[multi_lib_example]} (expected tier1_sim)")
print(f"{single_lib_example}: {sample_tiers[single_lib_example]} (expected tier2_sim: single-library and in COCONUT)")
print(pd.Series(sample_tiers).value_counts())
```

Cell 18 (markdown): "**Finding + what this means:** [confirm the two known examples
landed on the expected tier once run; record the overall sample's tier split — with only
50 structures this won't match the top-1 author's real-scale percentages yet, that
validation happens on the full held-out cohort in Task 9.]"

- [x] **Step 2: Graduate to `src/tiersim.py`**

```python
"""Tier-simulation harness (spec Section 4.2).

Labels held-out molecules into simulated novelty tiers so Channel
evaluations can report MRR@25 per tier, not only pooled, mirroring the
real competition's Class 1/2/3 split. Prototyped against real data in
notebooks/02_channel1_library_match.ipynb before graduating here
(structuring-ml-projects skill's graduation rule).

Candidate pool: callers pass the COCONUT `inchikey14` set as
`candidate_pool_inchikeys` (PubChem is deferred). Tier 3-sim is then
"single-library and not in COCONUT", reached naturally;
`forced_tier3_fraction` remains as an optional knob (default 0.0).
"""
import numpy as np
import pandas as pd

from src import config


def label_tiers(
    train_df: pd.DataFrame,
    held_out_inchikeys: set[str],
    candidate_pool_inchikeys: set[str],
    forced_tier3_fraction: float = 0.0,
    random_state: int = config.RANDOM_STATE,
) -> dict[str, str]:
    """Label each `inchikey14` in `held_out_inchikeys` into one of
    `"tier1_sim"`, `"tier2_sim"`, `"tier3_sim"` (spec Section 4.2):

    - tier1_sim: the structure was measured by more than one `ingest_lib`
      in `train_df` — one library's spectra can be reserved as "library"
      reference while another library's spectra are held out as "query",
      simulating "already has public reference spectra" (Class 1).
    - tier2_sim: single-library structure, present in
      `candidate_pool_inchikeys` — reachable by retrieval but not by
      direct library match (Class 2).
    - tier3_sim: not in `candidate_pool_inchikeys` (naturally, or via
      `forced_tier3_fraction` deliberately reassigning a random subset of
      otherwise-tier2_sim molecules) — simulates "not in PubChem" (Class 3).

    `forced_tier3_fraction` never reassigns tier1_sim molecules: a
    structure with public reference spectra is definitionally a known
    structure, so forcing it into "not in any database" would
    misrepresent the real Class 1/3 relationship.
    """
    lib_counts = train_df.groupby("inchikey14")["ingest_lib"].nunique()

    forced_tier3: set[str] = set()
    if forced_tier3_fraction > 0:
        eligible = sorted(
            key
            for key in held_out_inchikeys
            if key in candidate_pool_inchikeys and lib_counts.get(key, 0) <= 1
        )
        n_force = int(round(forced_tier3_fraction * len(eligible)))
        if n_force > 0:
            rng = np.random.default_rng(random_state)
            chosen = rng.choice(np.array(eligible, dtype=object), size=n_force, replace=False)
            forced_tier3 = set(chosen)

    tiers = {}
    for key in held_out_inchikeys:
        if key in forced_tier3:
            tiers[key] = "tier3_sim"
        elif lib_counts.get(key, 0) > 1:
            tiers[key] = "tier1_sim"
        elif key in candidate_pool_inchikeys:
            tiers[key] = "tier2_sim"
        else:
            tiers[key] = "tier3_sim"
    return tiers
```

- [x] **Step 3: Write the unit test**

```python
# tests/test_tiersim.py
import pandas as pd
import pytest

from src import tiersim


def _make_train_df():
    return pd.DataFrame(
        {
            "inchikey14": ["K1", "K1", "K2", "K3"],
            "ingest_lib": ["gnps", "massbank", "gnps", "gnps"],
        }
    )


def test_label_tiers_assigns_tier1_sim_to_multi_library_structures():
    train_df = _make_train_df()

    tiers = tiersim.label_tiers(
        train_df, held_out_inchikeys={"K1"}, candidate_pool_inchikeys={"K1", "K2"}
    )

    assert tiers == {"K1": "tier1_sim"}


def test_label_tiers_assigns_tier2_sim_to_single_library_in_pool_structures():
    train_df = _make_train_df()

    tiers = tiersim.label_tiers(
        train_df, held_out_inchikeys={"K2"}, candidate_pool_inchikeys={"K1", "K2"}
    )

    assert tiers == {"K2": "tier2_sim"}


def test_label_tiers_assigns_tier3_sim_to_structures_outside_the_candidate_pool():
    train_df = _make_train_df()

    tiers = tiersim.label_tiers(
        train_df, held_out_inchikeys={"K3"}, candidate_pool_inchikeys={"K1", "K2"}
    )

    assert tiers == {"K3": "tier3_sim"}


def test_label_tiers_forced_tier3_fraction_reassigns_only_tier2_eligible_molecules():
    train_df = pd.DataFrame({"inchikey14": ["A", "B", "C", "D"], "ingest_lib": ["gnps"] * 4})
    held_out = {"A", "B", "C", "D"}
    pool = {"A", "B", "C", "D"}

    tiers = tiersim.label_tiers(train_df, held_out, pool, forced_tier3_fraction=0.5, random_state=42)

    assert set(tiers.keys()) == held_out
    assert list(tiers.values()).count("tier3_sim") == 2
    assert list(tiers.values()).count("tier2_sim") == 2


def test_label_tiers_forced_tier3_fraction_never_reassigns_tier1_sim_molecules():
    train_df = _make_train_df()

    tiers = tiersim.label_tiers(
        train_df,
        held_out_inchikeys={"K1"},
        candidate_pool_inchikeys={"K1", "K2"},
        forced_tier3_fraction=1.0,
        random_state=42,
    )

    assert tiers == {"K1": "tier1_sim"}


def test_label_tiers_is_deterministic_given_random_state():
    train_df = pd.DataFrame({"inchikey14": ["A", "B", "C", "D"], "ingest_lib": ["gnps"] * 4})
    held_out = {"A", "B", "C", "D"}
    pool = {"A", "B", "C", "D"}

    tiers_a = tiersim.label_tiers(train_df, held_out, pool, forced_tier3_fraction=0.5, random_state=7)
    tiers_b = tiersim.label_tiers(train_df, held_out, pool, forced_tier3_fraction=0.5, random_state=7)

    assert tiers_a == tiers_b
```

- [x] **Step 4: Run the test**

Run: `pytest tests/test_tiersim.py -v`
Expected: 6 passed.

- [x] **Step 5: Commit**

```bash
git add notebooks/02_channel1_library_match.ipynb src/tiersim.py tests/test_tiersim.py
git commit -m "Prototype+graduate src.tiersim.label_tiers (spec Section 4.2)"
```

---

## Task 6: Library-Pool and Query-Row Assignment — Prototype, Then Graduate

**Files:**
- Modify: `notebooks/02_channel1_library_match.ipynb`, `src/tiersim.py`, `tests/test_tiersim.py`

**Interfaces:**
- Consumes: `label_tiers` output (Task 5).
- Produces: `tiersim.build_library_pool_mask(train_df: pd.DataFrame, fold_train_mask:
  pd.Series, tiers: dict[str, str], random_state: int = config.RANDOM_STATE) ->
  pd.Series`, `tiersim.build_query_rows(train_df: pd.DataFrame, tiers: dict[str, str],
  library_pool_mask: pd.Series) -> pd.Index`.

- [x] **Step 1: Prototype in the notebook — verify the multi-library example gets split correctly**

Cell 19 (markdown): "**What we're doing:** for `multi_lib_example` (tier1_sim), exactly
one of its two libraries' rows should end up in the library pool, and the other should
become a query row — never both, never neither. Check that directly."

Cell 20 (code):
```python
def build_library_pool_mask(train_df, fold_train_mask, tiers, random_state=config.RANDOM_STATE):
    rng = np.random.default_rng(random_state)
    mask = fold_train_mask.copy()
    for inchikey14, tier in sorted(tiers.items()):
        if tier != "tier1_sim":
            continue
        rows = train_df.index[train_df["inchikey14"] == inchikey14]
        libs = sorted(train_df.loc[rows, "ingest_lib"].unique())
        reference_lib = rng.choice(np.array(libs, dtype=object))
        reference_rows = rows[train_df.loc[rows, "ingest_lib"] == reference_lib]
        mask.loc[reference_rows] = True
    return mask


def build_query_rows(train_df, tiers, library_pool_mask):
    held_out_mask = train_df["inchikey14"].isin(tiers.keys())
    return train_df.index[held_out_mask & ~library_pool_mask]
```

Cell 21 (code):
```python
sample_fold_train_mask = pd.Series(False, index=sample_train.index)  # everything held out, for this prototype

sample_library_mask = build_library_pool_mask(sample_train, sample_fold_train_mask, sample_tiers, config.RANDOM_STATE)
sample_query_rows = build_query_rows(sample_train, sample_tiers, sample_library_mask)

multi_lib_row_idx = sample_train.index[sample_train["inchikey14"] == multi_lib_example]
print("multi_lib_example rows reserved as library:", sample_library_mask.loc[multi_lib_row_idx].sum(), "(expected 1)")
print("multi_lib_example rows used as query:", sample_train.loc[sample_query_rows, "inchikey14"].eq(multi_lib_example).sum(), "(expected 1)")
```

Cell 22 (markdown): "**Finding + what this means:** [confirm both counts are exactly 1
once run — a 0 or 2 here means `build_library_pool_mask`/`build_query_rows` has a bug,
since a tier1_sim molecule must have exactly one library reserved and the rest queried.]"

- [x] **Step 2: Graduate to `src/tiersim.py`**

Append (verbatim) to `src/tiersim.py`:

```python
def build_library_pool_mask(
    train_df: pd.DataFrame,
    fold_train_mask: pd.Series,
    tiers: dict[str, str],
    random_state: int = config.RANDOM_STATE,
) -> pd.Series:
    """The "library" side of a tier-simulation evaluation: `fold_train_mask`
    plus, for each tier1_sim held-out molecule, exactly one of its
    `ingest_lib`s' rows (chosen deterministically via `random_state`),
    simulating "this structure already has public reference spectra
    elsewhere" while leaving its other library's rows free to be scored
    as a query in `build_query_rows`. Prototyped in
    notebooks/02_channel1_library_match.ipynb before graduating here.
    """
    rng = np.random.default_rng(random_state)
    mask = fold_train_mask.copy()
    for inchikey14, tier in sorted(tiers.items()):
        if tier != "tier1_sim":
            continue
        rows = train_df.index[train_df["inchikey14"] == inchikey14]
        libs = sorted(train_df.loc[rows, "ingest_lib"].unique())
        reference_lib = rng.choice(np.array(libs, dtype=object))
        reference_rows = rows[train_df.loc[rows, "ingest_lib"] == reference_lib]
        mask.loc[reference_rows] = True
    return mask


def build_query_rows(
    train_df: pd.DataFrame,
    tiers: dict[str, str],
    library_pool_mask: pd.Series,
) -> pd.Index:
    """Rows to use as query evidence: every row belonging to a held-out
    `inchikey14` (a key of `tiers`) that was NOT reserved into the library
    pool. For tier1_sim molecules this is their non-reserved library's
    rows; for tier2_sim/tier3_sim molecules (single-library, nothing
    reserved) this is all of their rows.
    """
    held_out_mask = train_df["inchikey14"].isin(tiers.keys())
    return train_df.index[held_out_mask & ~library_pool_mask]
```

- [x] **Step 3: Write the unit test**

```python
# append to tests/test_tiersim.py
import numpy as np
import pandas as pd
import pytest

from src import tiersim  # already imported above; re-listed for clarity


def _make_pool_train_df():
    return pd.DataFrame(
        {
            "inchikey14": ["K1", "K1", "K2", "K3"],
            "ingest_lib": ["gnps", "massbank", "gnps", "gnps"],
        }
    )


def test_build_library_pool_mask_keeps_the_base_fold_train_mask():
    train_df = _make_pool_train_df()
    fold_train_mask = pd.Series([False, False, True, True], index=train_df.index)
    tiers = {"K1": "tier1_sim"}

    mask = tiersim.build_library_pool_mask(train_df, fold_train_mask, tiers, random_state=42)

    assert mask[2] and mask[3]


def test_build_library_pool_mask_adds_exactly_one_library_for_tier1_sim_molecules():
    train_df = _make_pool_train_df()
    fold_train_mask = pd.Series([False, False, False, False], index=train_df.index)
    tiers = {"K1": "tier1_sim"}

    mask = tiersim.build_library_pool_mask(train_df, fold_train_mask, tiers, random_state=42)

    assert mask[[0, 1]].sum() == 1


def test_build_library_pool_mask_does_not_touch_non_tier1_sim_molecules():
    train_df = _make_pool_train_df()
    fold_train_mask = pd.Series([False, False, False, False], index=train_df.index)
    tiers = {"K2": "tier2_sim", "K3": "tier3_sim"}

    mask = tiersim.build_library_pool_mask(train_df, fold_train_mask, tiers, random_state=42)

    assert not mask.any()


def test_build_query_rows_excludes_rows_reserved_for_the_library_pool():
    train_df = _make_pool_train_df()
    fold_train_mask = pd.Series([False, False, False, False], index=train_df.index)
    tiers = {"K1": "tier1_sim"}
    library_mask = tiersim.build_library_pool_mask(train_df, fold_train_mask, tiers, random_state=42)

    query_rows = tiersim.build_query_rows(train_df, tiers, library_mask)

    assert len(query_rows) == 1
    assert train_df.loc[query_rows, "inchikey14"].iloc[0] == "K1"


def test_build_query_rows_returns_all_rows_for_single_library_held_out_molecules():
    train_df = _make_pool_train_df()
    fold_train_mask = pd.Series([False, False, False, False], index=train_df.index)
    tiers = {"K2": "tier2_sim"}
    library_mask = tiersim.build_library_pool_mask(train_df, fold_train_mask, tiers, random_state=42)

    query_rows = tiersim.build_query_rows(train_df, tiers, library_mask)

    assert list(query_rows) == [2]
```

- [x] **Step 4: Run the test**

Run: `pytest tests/test_tiersim.py -v`
Expected: 11 passed.

- [x] **Step 5: Commit**

```bash
git add notebooks/02_channel1_library_match.ipynb src/tiersim.py tests/test_tiersim.py
git commit -m "Prototype+graduate src.tiersim library-pool/query-row assignment"
```

---

## Task 7: Reference Library Index — Prototype, Then Graduate

**Files:**
- Modify: `notebooks/02_channel1_library_match.ipynb`
- Create: `src/candidates.py`
- Test: `tests/test_candidates.py`

**Interfaces:**
- Consumes: `features.neutral_mass`, `similarity.clean_spectrum` (Task 2).
- Produces: `candidates.ReferenceLibrary` (dataclass), `candidates.build_reference_library`,
  `candidates.candidates_within_ppm`.

- [x] **Step 1: Prototype in the notebook — check the ppm window returns a sane candidate count on real masses**

Cell 23 (markdown): "**What we're doing:** build a neutral-mass-sorted index over
`sample_train` and check that a real molecule's own neutral mass, queried at the top-1
solution's `PPM_WIN=8.5`, returns at least itself as a candidate — and that a wildly
different target mass returns nothing."

Cell 24 (code):
```python
from dataclasses import dataclass


@dataclass
class ReferenceLibrary:
    inchikey14: np.ndarray
    neutral_mass: np.ndarray
    cleaned_mz: list
    cleaned_probs: list


def build_reference_library(library_df, entropy_weight=True, intensity_floor=0.002, max_peaks=256, intensity_power=1.0):
    from src import features

    neutral_mass = features.neutral_mass(library_df["precursor_mz"].to_numpy(), library_df["adduct"].to_numpy())
    valid = ~np.isnan(neutral_mass)
    library_df = library_df.loc[valid].reset_index(drop=True)
    neutral_mass = neutral_mass[valid]

    order = np.argsort(neutral_mass)
    neutral_mass = neutral_mass[order]
    inchikey14 = library_df["inchikey14"].to_numpy()[order]
    mzs = library_df["ms2_mzs"].to_numpy()[order]
    intensities = library_df["ms2_normalized_intensities"].to_numpy()[order]

    cleaned_mz, cleaned_probs = [], []
    for mz, intensity in zip(mzs, intensities):
        clean_mz, clean_probs = clean_spectrum(mz, intensity, intensity_floor, max_peaks, intensity_power, entropy_weight)
        cleaned_mz.append(clean_mz)
        cleaned_probs.append(clean_probs)

    return ReferenceLibrary(inchikey14=inchikey14, neutral_mass=neutral_mass, cleaned_mz=cleaned_mz, cleaned_probs=cleaned_probs)


def candidates_within_ppm(library, target_mass, ppm_window):
    tol = target_mass * ppm_window / 1e6
    lo = np.searchsorted(library.neutral_mass, target_mass - tol, side="left")
    hi = np.searchsorted(library.neutral_mass, target_mass + tol, side="right")
    return np.arange(lo, hi)
```

Cell 25 (code):
```python
from src import features

sample_library = build_reference_library(sample_train)
target_row = sample_train[sample_train["inchikey14"] == multi_lib_example].iloc[0]
target_mass = features.neutral_mass(np.array([target_row["precursor_mz"]]), np.array([target_row["adduct"]]))[0]

own_candidates = candidates_within_ppm(sample_library, target_mass, ppm_window=8.5)
far_candidates = candidates_within_ppm(sample_library, target_mass=target_mass + 50.0, ppm_window=8.5)

print(f"candidates at own mass ({target_mass:.4f}): {len(own_candidates)}, includes self: "
      f"{multi_lib_example in sample_library.inchikey14[own_candidates]}")
print(f"candidates 50 Da away: {len(far_candidates)} (expected 0)")
```

Cell 26 (markdown): "**Finding + what this means:** [confirm the molecule finds itself
in its own ppm window and that a target 50 Da away returns nothing — if the molecule
doesn't find itself, `features.neutral_mass` or the ppm arithmetic has a sign/scale bug
that would silently break every later Channel 1 result.]"

- [x] **Step 2: Graduate to `src/candidates.py`**

```python
"""Reference-spectra library index for Channel 1 (library match, spec Section 5).

Prototyped against real data in notebooks/02_channel1_library_match.ipynb
before graduating here (structuring-ml-projects skill's graduation rule).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import features, similarity


@dataclass
class ReferenceLibrary:
    """A cleaned, neutral-mass-sorted reference library for ppm-window candidate lookup."""

    inchikey14: np.ndarray
    neutral_mass: np.ndarray
    cleaned_mz: list
    cleaned_probs: list


def build_reference_library(
    library_df: pd.DataFrame,
    entropy_weight: bool = True,
    intensity_floor: float = 0.002,
    max_peaks: int = 256,
    intensity_power: float = 1.0,
) -> ReferenceLibrary:
    """Clean every spectrum in `library_df` once (`similarity.clean_spectrum`)
    and index it by ascending neutral mass (`features.neutral_mass`) for
    `candidates_within_ppm`. Rows whose adduct is outside
    `config.ADDUCTS` (the ten test-set adducts) are dropped — see
    `src/features.py::neutral_mass`'s coverage note.
    """
    neutral_mass = features.neutral_mass(
        library_df["precursor_mz"].to_numpy(), library_df["adduct"].to_numpy()
    )
    valid = ~np.isnan(neutral_mass)
    library_df = library_df.loc[valid].reset_index(drop=True)
    neutral_mass = neutral_mass[valid]

    order = np.argsort(neutral_mass)
    neutral_mass = neutral_mass[order]
    inchikey14 = library_df["inchikey14"].to_numpy()[order]
    mzs = library_df["ms2_mzs"].to_numpy()[order]
    intensities = library_df["ms2_normalized_intensities"].to_numpy()[order]

    cleaned_mz, cleaned_probs = [], []
    for mz, intensity in zip(mzs, intensities):
        clean_mz, clean_probs = similarity.clean_spectrum(
            mz, intensity, intensity_floor, max_peaks, intensity_power, entropy_weight
        )
        cleaned_mz.append(clean_mz)
        cleaned_probs.append(clean_probs)

    return ReferenceLibrary(
        inchikey14=inchikey14,
        neutral_mass=neutral_mass,
        cleaned_mz=cleaned_mz,
        cleaned_probs=cleaned_probs,
    )


def candidates_within_ppm(
    library: ReferenceLibrary, target_mass: float, ppm_window: float
) -> np.ndarray:
    """Indices into `library` whose `neutral_mass` is within `ppm_window`
    ppm of `target_mass` (top-1 solution's `PPM_WIN`, default 8.5)."""
    tol = target_mass * ppm_window / 1e6
    lo = np.searchsorted(library.neutral_mass, target_mass - tol, side="left")
    hi = np.searchsorted(library.neutral_mass, target_mass + tol, side="right")
    return np.arange(lo, hi)
```

- [x] **Step 3: Write the unit test**

```python
# tests/test_candidates.py
import numpy as np
import pandas as pd
import pytest

from src import candidates, config


def _make_library_df():
    proton = config.ADDUCTS["[M+H]+"][2]
    return pd.DataFrame(
        {
            "inchikey14": ["AAAA", "BBBB"],
            "precursor_mz": [100.0 + proton, 200.0 + proton],
            "adduct": ["[M+H]+", "[M+H]+"],
            "ms2_mzs": [np.array([50.0, 60.0]), np.array([70.0, 80.0])],
            "ms2_normalized_intensities": [np.array([1.0, 0.5]), np.array([1.0, 0.8])],
        }
    )


def test_build_reference_library_sorts_by_ascending_neutral_mass():
    library_df = _make_library_df().iloc[::-1].reset_index(drop=True)

    library = candidates.build_reference_library(library_df)

    assert list(library.neutral_mass) == sorted(library.neutral_mass)
    assert library.neutral_mass[0] == pytest.approx(100.0, abs=1e-6)
    assert library.inchikey14[0] == "AAAA"


def test_build_reference_library_drops_rows_with_unsupported_adducts():
    library_df = _make_library_df()
    library_df.loc[2] = {
        "inchikey14": "CCCC",
        "precursor_mz": 999.0,
        "adduct": "[2M+Na]+",
        "ms2_mzs": np.array([10.0]),
        "ms2_normalized_intensities": np.array([1.0]),
    }

    library = candidates.build_reference_library(library_df)

    assert "CCCC" not in library.inchikey14
    assert len(library.inchikey14) == 2


def test_build_reference_library_stores_cleaned_spectra_per_row():
    library_df = _make_library_df()

    library = candidates.build_reference_library(library_df, entropy_weight=False)

    assert len(library.cleaned_mz) == 2
    for probs in library.cleaned_probs:
        assert probs.sum() == pytest.approx(1.0)


def test_candidates_within_ppm_finds_the_matching_mass():
    library_df = _make_library_df()
    library = candidates.build_reference_library(library_df)

    idx = candidates.candidates_within_ppm(library, target_mass=100.0, ppm_window=8.5)

    assert list(idx) == [0]
    assert library.inchikey14[idx[0]] == "AAAA"


def test_candidates_within_ppm_excludes_masses_outside_the_window():
    library_df = _make_library_df()
    library = candidates.build_reference_library(library_df)

    idx = candidates.candidates_within_ppm(library, target_mass=100.0, ppm_window=1.0)

    assert list(idx) == [0]
    idx_far = candidates.candidates_within_ppm(library, target_mass=150.0, ppm_window=8.5)
    assert len(idx_far) == 0
```

- [x] **Step 4: Run the test**

Run: `pytest tests/test_candidates.py -v`
Expected: 5 passed.

- [x] **Step 5: Commit**

```bash
git add notebooks/02_channel1_library_match.ipynb src/candidates.py tests/test_candidates.py
git commit -m "Prototype+graduate src.candidates.ReferenceLibrary (ppm-window index)"
```

---

## Task 8: Channel 1 Retrieval + Submission Format — Prototype, Then Graduate

**Files:**
- Modify: `notebooks/02_channel1_library_match.ipynb`
- Create: `src/channel1.py`
- Test: `tests/test_channel1.py`

**Interfaces:**
- Consumes: `similarity.*` (Tasks 2-4), `candidates.*` (Task 7), `features.neutral_mass`,
  `config.TOPN`.
- Produces: `channel1.predict_channel1(...)`, `channel1.inchikey14_to_smiles(...)`,
  `channel1.to_submission_format(...)`.

- [x] **Step 1: Prototype in the notebook — run Channel 1 on the real prototyping sample and eyeball the result**

Cell 27 (markdown): "**What we're doing:** tie everything together and run Channel 1 on
`multi_lib_example`'s query spectrum against `sample_library`. Its own structure should
rank first — this is the single most important sanity check before scaling up to the full
held-out cohort in Task 9, since a bug here would silently produce a low but plausible-
looking MRR@25 instead of an obvious crash."

Cell 28 (code):
```python
from collections import defaultdict


def predict_channel1(query_df, library, ppm_window=8.5, entropy_weight=True, intensity_floor=0.002, max_peaks=256, intensity_power=1.0, mz_tolerance=0.01):
    query_neutral_mass = features.neutral_mass(query_df["precursor_mz"].to_numpy(), query_df["adduct"].to_numpy())
    best_score = defaultdict(dict)

    for row_idx, (_, row) in enumerate(query_df.iterrows()):
        target_mass = query_neutral_mass[row_idx]
        if np.isnan(target_mass):
            continue
        molecule_id = row["molecule_id"]
        query_mz, query_probs = clean_spectrum(row["ms2_mzs"], row["ms2_normalized_intensities"], intensity_floor, max_peaks, intensity_power, entropy_weight)
        if len(query_mz) == 0:
            continue

        cand_idx = candidates_within_ppm(library, target_mass, ppm_window)
        for i in cand_idx:
            ref_mz, ref_probs = library.cleaned_mz[i], library.cleaned_probs[i]
            if len(ref_mz) == 0:
                continue
            score = (entropy_similarity if entropy_weight else cosine_similarity)(query_mz, query_probs, ref_mz, ref_probs, mz_tolerance)
            key = library.inchikey14[i]
            if score > best_score[molecule_id].get(key, -1.0):
                best_score[molecule_id][key] = score

    return {mid: sorted(scores.items(), key=lambda item: -item[1]) for mid, scores in best_score.items()}
```

Cell 29 (code):
```python
# Reuse Task 6's split: multi_lib_example's non-reserved library row is the query.
proto_query_df = sample_train.loc[sample_query_rows].copy()
proto_query_df["molecule_id"] = proto_query_df["inchikey14"]
proto_library = build_reference_library(sample_train.loc[sample_library_mask])

proto_predictions = predict_channel1(proto_query_df, proto_library, ppm_window=8.5)

top5 = proto_predictions[multi_lib_example][:5]
print(f"top-5 candidates for {multi_lib_example}:")
for inchikey14, score in top5:
    print(f"  {inchikey14}: {score:.4f}" + ("  <- itself" if inchikey14 == multi_lib_example else ""))
```

Cell 30 (markdown): "**Finding + what this means:** [confirm `multi_lib_example` ranks
at or near the top of its own top-5 once run. If it doesn't, stop and debug here — do not
proceed to Task 9's full-scale gated comparison on top of an unverified retrieval loop.]"

- [x] **Step 2: Prototype the submission-format conversion**

Cell 31 (code):
```python
def inchikey14_to_smiles(train_df):
    return train_df.drop_duplicates("inchikey14").set_index("inchikey14")["normalized_smiles"].to_dict()


def to_submission_format(ranked_predictions, smiles_lookup, topn=config.TOPN):
    submission = {}
    for molecule_id, ranked in ranked_predictions.items():
        smiles_list = [smiles_lookup[k] for k, _ in ranked[:topn] if k in smiles_lookup]
        submission[molecule_id] = smiles_list
    return submission
```

Cell 32 (code):
```python
proto_smiles_lookup = inchikey14_to_smiles(train)  # full train, so every candidate resolves
proto_submission = to_submission_format(proto_predictions, proto_smiles_lookup, topn=5)
print(proto_submission[multi_lib_example])
```

Cell 33 (markdown): "**Finding + what this means:** [confirm the output is a list of
valid-looking SMILES strings, length <= 5, once run.]"

- [x] **Step 3: Graduate to `src/channel1.py`**

```python
"""Channel 1: direct library match via spectral similarity (spec Section 5).

Prototyped against real data in notebooks/02_channel1_library_match.ipynb
before graduating here (structuring-ml-projects skill's graduation rule).
"""
from collections import defaultdict

import numpy as np
import pandas as pd

from src import config, features, similarity
from src.candidates import ReferenceLibrary, candidates_within_ppm


def predict_channel1(
    query_df: pd.DataFrame,
    library: ReferenceLibrary,
    ppm_window: float = 8.5,
    entropy_weight: bool = True,
    intensity_floor: float = 0.002,
    max_peaks: int = 256,
    intensity_power: float = 1.0,
    mz_tolerance: float = 0.01,
) -> dict[str, list[tuple[str, float]]]:
    """For each `molecule_id` in `query_df`, score every library candidate
    within `ppm_window` ppm of any of its spectra's neutral mass, keeping
    the MAX similarity per candidate `inchikey14` across all of the
    molecule's spectra (mirrors the top-1 solution's `lib_sim`). Returns
    `molecule_id -> [(inchikey14, score), ...]` sorted by descending score.

    **Design note:** groups by whatever is in `query_df`'s `molecule_id`
    column — for a real submission that is the competition's own
    `molecule_id`, but for the tier-simulation harness the caller
    deliberately sets `query_df["molecule_id"] = query_df["inchikey14"]`
    so held-out spectra aggregate by structure, matching how
    `split_by_inchikey14` groups folds.

    Rows whose adduct is outside `config.ADDUCTS`, or whose spectrum is
    empty after `similarity.clean_spectrum`, contribute no evidence and
    are silently skipped.
    """
    query_neutral_mass = features.neutral_mass(
        query_df["precursor_mz"].to_numpy(), query_df["adduct"].to_numpy()
    )
    best_score: dict[str, dict[str, float]] = defaultdict(dict)

    for row_idx, (_, row) in enumerate(query_df.iterrows()):
        target_mass = query_neutral_mass[row_idx]
        if np.isnan(target_mass):
            continue
        molecule_id = row["molecule_id"]
        query_mz, query_probs = similarity.clean_spectrum(
            row["ms2_mzs"],
            row["ms2_normalized_intensities"],
            intensity_floor,
            max_peaks,
            intensity_power,
            entropy_weight,
        )
        if len(query_mz) == 0:
            continue

        cand_idx = candidates_within_ppm(library, target_mass, ppm_window)
        for i in cand_idx:
            ref_mz, ref_probs = library.cleaned_mz[i], library.cleaned_probs[i]
            if len(ref_mz) == 0:
                continue
            if entropy_weight:
                score = similarity.entropy_similarity(query_mz, query_probs, ref_mz, ref_probs, mz_tolerance)
            else:
                score = similarity.cosine_similarity(query_mz, query_probs, ref_mz, ref_probs, mz_tolerance)
            key = library.inchikey14[i]
            if score > best_score[molecule_id].get(key, -1.0):
                best_score[molecule_id][key] = score

    return {
        molecule_id: sorted(scores.items(), key=lambda item: -item[1])
        for molecule_id, scores in best_score.items()
    }


def inchikey14_to_smiles(train_df: pd.DataFrame) -> dict[str, str]:
    """One representative `normalized_smiles` per `inchikey14` (first
    occurrence). Exact choice among duplicates doesn't matter for scoring:
    `evaluate.mrr_at_25` matches by re-derived InChIKey14, not by string
    equality, so any valid SMILES reducing to that InChIKey14 is
    equivalent."""
    return (
        train_df.drop_duplicates("inchikey14")
        .set_index("inchikey14")["normalized_smiles"]
        .to_dict()
    )


def to_submission_format(
    ranked_predictions: dict[str, list[tuple[str, float]]],
    smiles_lookup: dict[str, str],
    topn: int = config.TOPN,
) -> dict[str, list[str]]:
    """Convert `predict_channel1`'s `inchikey14`-ranked output into the
    `molecule_id -> [smiles, ...]` shape `evaluate.mrr_at_25` expects.
    Candidates with no entry in `smiles_lookup` are dropped rather than
    raising."""
    submission = {}
    for molecule_id, ranked in ranked_predictions.items():
        smiles_list = [
            smiles_lookup[inchikey14]
            for inchikey14, _score in ranked[:topn]
            if inchikey14 in smiles_lookup
        ]
        submission[molecule_id] = smiles_list
    return submission
```

- [x] **Step 4: Write the unit test**

```python
# tests/test_channel1.py
import numpy as np
import pandas as pd
import pytest

from src import candidates, channel1, config


def _make_query_and_library():
    proton = config.ADDUCTS["[M+H]+"][2]
    library_df = pd.DataFrame(
        {
            "inchikey14": ["AAAA", "BBBB"],
            "precursor_mz": [100.0 + proton, 100.0 + proton],
            "adduct": ["[M+H]+", "[M+H]+"],
            "ms2_mzs": [np.array([50.0, 60.0]), np.array([90.0, 95.0])],
            "ms2_normalized_intensities": [np.array([1.0, 0.5]), np.array([1.0, 0.5])],
        }
    )
    query_df = pd.DataFrame(
        {
            "molecule_id": ["m1"],
            "precursor_mz": [100.0 + proton],
            "adduct": ["[M+H]+"],
            "ms2_mzs": [np.array([50.0, 60.0])],
            "ms2_normalized_intensities": [np.array([1.0, 0.5])],
        }
    )
    return query_df, library_df


def test_predict_channel1_ranks_the_matching_candidate_first():
    query_df, library_df = _make_query_and_library()
    library = candidates.build_reference_library(library_df)

    predictions = channel1.predict_channel1(query_df, library, ppm_window=8.5)

    assert predictions["m1"][0][0] == "AAAA"
    assert predictions["m1"][0][1] > predictions["m1"][1][1]


def test_predict_channel1_excludes_candidates_outside_the_ppm_window():
    query_df, library_df = _make_query_and_library()
    library_df.loc[1, "precursor_mz"] = 1000.0
    library = candidates.build_reference_library(library_df)

    predictions = channel1.predict_channel1(query_df, library, ppm_window=8.5)

    assert [key for key, _ in predictions["m1"]] == ["AAAA"]


def test_predict_channel1_aggregates_multiple_query_spectra_by_max_score():
    library_df = _make_query_and_library()[1]
    library = candidates.build_reference_library(library_df)
    proton = config.ADDUCTS["[M+H]+"][2]
    query_df = pd.DataFrame(
        {
            "molecule_id": ["m1", "m1"],
            "precursor_mz": [100.0 + proton, 100.0 + proton],
            "adduct": ["[M+H]+", "[M+H]+"],
            "ms2_mzs": [np.array([50.0, 60.0]), np.array([999.0])],
            "ms2_normalized_intensities": [np.array([1.0, 0.5]), np.array([1.0])],
        }
    )

    predictions = channel1.predict_channel1(query_df, library, ppm_window=8.5)

    assert predictions["m1"][0][0] == "AAAA"


def test_predict_channel1_cosine_arm_also_ranks_the_matching_candidate_first():
    query_df, library_df = _make_query_and_library()
    library = candidates.build_reference_library(library_df, entropy_weight=False)

    predictions = channel1.predict_channel1(query_df, library, ppm_window=8.5, entropy_weight=False)

    assert predictions["m1"][0][0] == "AAAA"


def test_inchikey14_to_smiles_picks_one_representative_smiles_per_structure():
    train_df = pd.DataFrame({"inchikey14": ["AAAA", "AAAA", "BBBB"], "normalized_smiles": ["CCO", "CCO", "CCN"]})

    lookup = channel1.inchikey14_to_smiles(train_df)

    assert lookup == {"AAAA": "CCO", "BBBB": "CCN"}


def test_to_submission_format_maps_inchikey14_to_smiles_and_truncates_to_topn():
    ranked = {"m1": [("AAAA", 0.9), ("BBBB", 0.5), ("CCCC", 0.1)]}
    smiles_lookup = {"AAAA": "CCO", "BBBB": "CCN", "CCCC": "CCC"}

    submission = channel1.to_submission_format(ranked, smiles_lookup, topn=2)

    assert submission == {"m1": ["CCO", "CCN"]}


def test_to_submission_format_skips_candidates_missing_from_the_smiles_lookup():
    ranked = {"m1": [("AAAA", 0.9), ("UNKNOWN", 0.5)]}
    smiles_lookup = {"AAAA": "CCO"}

    submission = channel1.to_submission_format(ranked, smiles_lookup, topn=25)

    assert submission == {"m1": ["CCO"]}
```

- [x] **Step 5: Run the test**

Run: `pytest tests/test_channel1.py -v`
Expected: 7 passed.

- [x] **Step 6: Commit**

```bash
git add notebooks/02_channel1_library_match.ipynb src/channel1.py tests/test_channel1.py
git commit -m "Prototype+graduate src.channel1 (retrieval + submission-format conversion)"
```

---

## Task 9: The Gate — Full Tier-Stratified Evaluation and Paired Comparison

> **DONE 2026-09-22, per the AMENDMENT at the top of this file, not per the literal steps
> below.** The step text that follows still describes the superseded three-tier / COCONUT-pool
> / class-mix-reweighted design; the amendment's point 1 removed all three from Channel 1.
> What actually ran is in `notebooks/02_channel1_library_match.ipynb`'s "Tarea 9" section
> (with its real outputs committed): tier1_sim vs. no reference on a 3,000-structure
> {riken, massbank, mona, msdial} cohort with near-duplicates collapsed first, plus the two
> report-only sets. **Result: the gate PASSES** — MRR@25 entropy 0.6995 vs cosine 0.6778 on
> 1,146 corrected tier1_sim molecules, paired delta +0.0218, 95% CI [0.0128, 0.0307],
> bootstrap CI [0.0130, 0.0307]; near-duplicate rule 52.8% (cosine>=0.99: 70.7%), dropping
> usable tier1_sim from 80.97% to 38.2%; noise floor sd 0.0118; `enveda-np-examples` 0.9309
> (0.9464 without its 35/80 eV-only rows), CASMI 2017 use B 0.8362. Full write-up in
> `README.md`'s Progress log and its "Row-wise noise floor" section.
>
> Running it on this machine at all needed three separately measured fixes — see the
> notebook's Task 9 preamble and commits e173a51, 60271ee, 3985938, d23e17b, ecfc94e.

**Files:**
- Modify: `notebooks/02_channel1_library_match.ipynb`
- Modify: `README.md`, `RESOURCES.md`

**Interfaces:**
- Consumes: every graduated `src/` module from Tasks 2-8, plus `config`,
  `data.split_by_inchikey14`, `evaluate.mrr_at_25`, `evaluate.reciprocal_rank`,
  `evaluate.paired_repeat_gate`, `evaluate.paired_bootstrap_ci`.
- Produces: the actual Section 4/5 gate decision — this is the step where "model quality"
  gets decided (structuring-ml-projects skill's step 6), distinct from every prototyping
  step above, which only checked plumbing correctness on a handful of examples.

**Important:** from this task on, use the graduated `src.similarity`, `src.tiersim`,
`src.candidates`, `src.channel1` module imports — not the notebook-local copies from
Tasks 2-8's prototyping cells. Restart the kernel before this task's first cell.

- [x] **Step 1: Build one fold's full tier-labeled cohort**

Cell 34 (code):
```python
import numpy as np
import pandas as pd

from src import candidates, channel1, config, data, evaluate, similarity, tiersim

train = data.load_raw_data(config.TRAIN_PARQUET)
folds = data.split_by_inchikey14(train, n_splits=5, random_state=config.RANDOM_STATE)
fold_train_idx, fold_val_idx = folds[0]
fold_train_mask = pd.Series(False, index=train.index)
fold_train_mask.iloc[fold_train_idx] = True

coconut = pd.read_csv(
    config.DATA_RAW_DIR / "coconut" / "coconut_csv_lite-09-2026.csv",
    usecols=["standard_inchi_key"],
)
candidate_pool_inchikeys = set(coconut["standard_inchi_key"].dropna().str.split("-").str[0])

NP_LIBS = ["riken", "gnps", "massbank", "mona", "msdial"]  # see Global Constraints
np_keys = set(train.loc[train["ingest_lib"].isin(NP_LIBS), "inchikey14"])

rng = np.random.default_rng(config.RANDOM_STATE)
val_inchikeys = [k for k in train.iloc[fold_val_idx]["inchikey14"].unique() if k in np_keys]
sample_size = min(3000, len(val_inchikeys))
sampled_inchikeys = set(rng.choice(val_inchikeys, size=sample_size, replace=False))

tiers = tiersim.label_tiers(
    train, sampled_inchikeys, candidate_pool_inchikeys,
    forced_tier3_fraction=0.0, random_state=config.RANDOM_STATE,
)

tier_counts = pd.Series(tiers).value_counts(normalize=True) * 100
print(tier_counts)

lib_counts = train.groupby("inchikey14")["ingest_lib"].nunique()
cohort_multi_lib_pct = 100 * np.mean([lib_counts[k] > 1 for k in sampled_inchikeys])
print(f"\ncross-library share within this cohort: {cohort_multi_lib_pct:.1f}% (must equal tier1_sim above)")
```

Cell 35 (markdown): "**Finding + what this means:** [record the printed tier
percentages once run. The check is that tier1_sim's share equals the cohort's
cross-library share printed above (they are the same condition, so a mismatch is a bug in
`label_tiers`). Do NOT compare the split to the forum's class-mix estimates: those come
from leaderboard probing and describe the test set, while this split describes the
natural-product part of train. Note that this cohort's tier1_sim share will be much higher
than the global 10.2%, because natural-product libraries overlap each other heavily.]"

- [x] **Step 2: Build the library pool and query set, run both arms**

Cell 36 (code):
```python
library_mask = tiersim.build_library_pool_mask(train, fold_train_mask, tiers, config.RANDOM_STATE)
query_rows = tiersim.build_query_rows(train, tiers, library_mask)

library_df = train.loc[library_mask]
query_df = train.loc[query_rows].copy()
query_df["molecule_id"] = query_df["inchikey14"]

print(f"library rows: {len(library_df)}, query rows: {len(query_df)}, query structures: {query_df['molecule_id'].nunique()}")

library_entropy = candidates.build_reference_library(library_df, entropy_weight=True)
library_cosine = candidates.build_reference_library(library_df, entropy_weight=False)

smiles_lookup = channel1.inchikey14_to_smiles(train)

pred_entropy = channel1.to_submission_format(
    channel1.predict_channel1(query_df, library_entropy, ppm_window=8.5, entropy_weight=True), smiles_lookup
)
pred_cosine = channel1.to_submission_format(
    channel1.predict_channel1(query_df, library_cosine, ppm_window=8.5, entropy_weight=False), smiles_lookup
)

answers = {key: smiles_lookup[key] for key in sampled_inchikeys if key in smiles_lookup}
print(f"answers: {len(answers)} (of {len(sampled_inchikeys)} sampled)")
```

- [x] **Step 3: Score pooled and per-tier MRR@25, run the paired gate**

Cell 37 (code):
```python
mrr_entropy_pooled = evaluate.mrr_at_25(pred_entropy, answers)
mrr_cosine_pooled = evaluate.mrr_at_25(pred_cosine, answers)
print(f"Pooled MRR@25 -- entropy: {mrr_entropy_pooled:.4f}, cosine: {mrr_cosine_pooled:.4f}")

per_molecule = pd.DataFrame({
    "inchikey14": list(answers.keys()),
    "tier": [tiers[k] for k in answers.keys()],
    "score_entropy": [evaluate.reciprocal_rank(pred_entropy.get(k, []), smi) for k, smi in answers.items()],
    "score_cosine": [evaluate.reciprocal_rank(pred_cosine.get(k, []), smi) for k, smi in answers.items()],
})
print(per_molecule.groupby("tier")[["score_entropy", "score_cosine"]].mean())
```

Cell 38 (markdown): "**Finding + what this means:** [record pooled and per-tier MRR@25
for both arms once run. Tier1_sim MRR should be dramatically higher than tier2/tier3_sim
for BOTH arms — Channel 1 can only find a structure that has a reference spectrum
somewhere in the library, so a tier1_sim MRR close to tier2/tier3_sim indicates a bug.
The pooled number here reflects this cohort's own tier mix, so it is not comparable to
the leaderboard; use the reweighted table below for that.]"

Cell 38b (code):
```python
# Class-mix estimates come from leaderboard probing, not from the host, so they are
# used only as a sensitivity range (see Global Constraints).
ASSUMED_MIXES = {
    "forum_16/45/39": {"tier1_sim": 0.16, "tier2_sim": 0.45, "tier3_sim": 0.39},
    "top1_12/50/38": {"tier1_sim": 0.12, "tier2_sim": 0.50, "tier3_sim": 0.38},
    "class2_from_forum_arithmetic_16/18/66": {"tier1_sim": 0.16, "tier2_sim": 0.18, "tier3_sim": 0.66},
}
tier_means = per_molecule.groupby("tier")[["score_entropy", "score_cosine"]].mean()

rows = []
for name, mix in ASSUMED_MIXES.items():
    rows.append({
        "mix": name,
        "entropy": sum(mix[t] * tier_means.loc[t, "score_entropy"] for t in mix if t in tier_means.index),
        "cosine": sum(mix[t] * tier_means.loc[t, "score_cosine"] for t in mix if t in tier_means.index),
    })
print(pd.DataFrame(rows))
```

Cell 38c (markdown): "**Finding + what this means:** [record the reweighted MRR@25
under each assumed mix. Channel 1 alone should land near the forum's library-only public
LB of ~0.15 under the 16% Class 1 mix (tier1_sim mean x 0.16, since tier2/tier3 score ~0
for a library match). If it lands far from that, suspect the cohort or the tier labeling
before trusting any gate result. Any tier absent from `tier_means` is silently skipped by
the sum above, so check all three tiers are present.]"

Cell 39 (code):
```python
deltas = (per_molecule["score_entropy"] - per_molecule["score_cosine"]).to_numpy()

gate_result = evaluate.paired_repeat_gate(deltas, confidence=0.95, min_effect_size=0.0)
print(gate_result)

boot_low, boot_high = evaluate.paired_bootstrap_ci(deltas, n_bootstrap=10000, random_state=config.RANDOM_STATE)
print(f"Bootstrap CI (10000 resamples): [{boot_low:.4f}, {boot_high:.4f}]")
```

Cell 40 (markdown): "**Finding + what this means:** [record `gate_result` and the
bootstrap CI once run. This answers spec Section 5's Channel 1 open question — does
entropy weighting beat plain cosine on our harness? Pre-registered rule (fixed here,
before running, per Section 4.5): pass condition is `gate_result.ci_low > 0`. If
`gate_result.passed` is False, this is a real negative/inconclusive result per Section
4.10's symmetric gate — entropy weighting does NOT get treated as better by default just
because the top-1 solution used it.]"

- [x] **Step 4: Measure the row-wise noise floor (spec Section 4.6)**

Cell 41 (code):
```python
n_resamples = 2000
resampled_means = np.empty(n_resamples)
scores = per_molecule["score_entropy"].to_numpy()
rng_noise = np.random.default_rng(config.RANDOM_STATE)
for i in range(n_resamples):
    sample = rng_noise.choice(scores, size=len(scores), replace=True)
    resampled_means[i] = sample.mean()

noise_floor_sd = float(resampled_means.std(ddof=1))
print(f"Row-wise noise floor (entropy arm, n={len(scores)} molecules): sd={noise_floor_sd:.4f}, "
      f"95% spread=[{np.percentile(resampled_means, 2.5):.4f}, {np.percentile(resampled_means, 97.5):.4f}]")
```

Cell 42 (markdown): "**Finding + what this means:** [record `noise_floor_sd` once run —
this is the number Section 4.6 requires logging in `README.md` and re-measuring whenever
the fold structure, candidate pool, or model class changes. Any future single-arm MRR@25
delta smaller than roughly this magnitude is not distinguishable from resampling noise at
this cohort size without either a bigger cohort or a paired comparison.]"

- [x] **Step 5: Update `README.md` and `RESOURCES.md`**

In `README.md`'s Progress log, add:
```markdown
- **Channel 1 (library match) + tier-simulation harness**: prototyped and graduated
  `src/similarity.py`, `src/tiersim.py`, `src/candidates.py`, `src/channel1.py`
  incrementally in `notebooks/02_channel1_library_match.ipynb`, per the
  `structuring-ml-projects` skill's notebook-first graduation rule. Ran the first paired
  gate (spec Section 4.4) comparing entropy weighting vs. plain cosine on [N] held-out
  molecules from fold 0: pooled MRR@25 entropy=[X], cosine=[Y]; per-tier breakdown
  tier1_sim=[..], tier2_sim=[..], tier3_sim=[..]; cohort tier balance [N1]%/[N2]%/[N3]%
  (natural-product libraries, COCONUT pool); reweighted MRR@25 under the assumed class
  mixes [range]. Gate result: [passed/did not pass], 95% CI
  [[low, high]]. Measured row-wise noise floor (spec Section 4.6, n=[N]): sd=[value] —
  re-measure whenever the fold structure, candidate pool, or model class changes.
```

In `README.md`'s Next steps, remove the two items this plan completes and add:
```markdown
- [ ] [Decide next channel or scale-up based on the Channel 1 gate result above — e.g.
  run the full val fold rather than a 3000-molecule sample if the gate result is
  borderline, per spec Section 4.3's power concerns.]
```

In `RESOURCES.md`, add directly below the `## Papers` section's Li et al. 2021 entry:
```markdown
- **Channel 1 open question answered** (`notebooks/02_channel1_library_match.ipynb`):
  entropy weighting [beat / did not beat] plain cosine on our own harness — [gate_result
  summary]. [If it did not beat cosine: this is a real negative result per spec Section
  4.10, not silently adopted from the top-1 solution's own self-reported number.]
```

- [x] **Step 6: Commit**

```bash
git add notebooks/02_channel1_library_match.ipynb README.md RESOURCES.md
git commit -m "Gate Channel 1: entropy vs cosine, tier-stratified paired comparison"
```

---

## What this plan deliberately does not cover

- **PubChem as a second candidate pool** — this plan uses COCONUT only (see Global
  Constraints). Adding a formula-filtered PubChem subset is deferred to the plan that
  builds the Class 2 retrieval channel; when it lands, `candidate_pool_inchikeys` in
  Task 9 is the only call site that needs to change.
- **Combining Channel 1 with the other channels** — the forum report that more aggressive
  library matching lowered the LB means the combined ranker needs its own gate.
- **Channel 1 becoming the submission's `submission/main.py` entrypoint** — per spec
  Section 6, only channels that clear the Section 4 gate on the full validation cohort
  (not this plan's bounded 3000-molecule first pass) get wired into `submission/`. That
  wiring, plus a full-fold performance/runtime pass on `predict_channel1`, is deferred
  until after this plan's gate result is in and reviewed.
- **Channels 2-4** (analog propagation, MetFrag-lite, spectrum-to-fingerprint) — separate
  plans per spec Section 5's per-channel loop, same as this one.
