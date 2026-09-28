# Sub-project C: trained candidate ranker — design

Date: 2026-09-28. Branch: `subproject-c-ranker`. Status: approved in chat, section by section.

## 1. Goal and success criterion

Replace the hand-weighted ordering of Channel 2's ungated candidates
(`lib + w * analog + v * fp_z`, `channel2.combined_score`, shipped as w=16, v=4, R1+R2 FPNet views)
with a trained LightGBM lambdarank model. Target: Class 2, i.e. separating the true structure
from same-formula isomers (~95% of the remaining gap per the forum's oracle decomposition,
RESOURCES.md / memory "top solution").

**Success = public LB > 0.317 + 0.002** (the shipped R1+R2 v=4 score plus the measured
resolution of our deterministic pipeline, README "Validation policy"), in one submission that
changes only the ranking of ungated candidates. The prediction is written in README before
submitting and the result is recorded whatever it is.

## 2. Constraints

- Validation policy (README): local harness = filter; LB = selector; one change per submission.
- Submission kernel runs on CPU (~20 min); the ranker must add at most seconds.
- Kaggle GPU quota 30 h/week: this sub-project uses **no GPU**. A K-fold FPNet retrain is a
  possible phase 2, decided only by the learning curve (Section 5, step 2).
- R1 and R2 never trained on the frozen cohorts `tuning` (1,500), `report_b` (500) and
  `report_a` (250) (`data/processed/fpnet/cohorts.json`); their FPNet scores on those are
  out-of-sample. `internal_val` (13,678) was not trained on either but chose the checkpoint
  (near out-of-sample, see Section 4.3).
- Never load the full `train.parquet` spectra in a smoke test; use reduced samples that include
  hub molecules (memories "notebook collaborative execution", "stress-test skewed real data").

## 3. Decisions taken in chat

1. Training data: molecules FPNet did not train on (no K-fold FPNet retrain now).
2. Class 1: the `gate_tau = 0.8` library gate stays unchanged; gated candidates keep going
   first, ordered by library score. The ranker only orders the ungated candidates and is
   trained under the **Class-2 condition** (every spectrum of the true structure removed from
   the reference library and the analog index, as in `class2eval`). Removing the gate is a
   possible later, separate submission.
3. Model: LightGBM `lambdarank`, one group per (molecule, draw); saved as a text model file
   (portable across LightGBM versions, unlike a pickled sklearn model). `lightgbm` installed in
   the `casmi2026` env with **pip** (never conda); Kaggle images ship it.
4. The shipped formula's score is itself a feature, so the model starts from what scores 0.317.
5. Excluded features: any "is a train structure" or "is in COCONUT / a curated DB" flag
   (leak in our harness; the 3rd-place team saw membership priors win locally and lose on LB).
6. `internal_val` molecules: whether they help is **measured** (Section 5, step 1b), not assumed.

## 4. Components and data flow

### 4.1 `src/ranker_features.py`

One pure function, used identically for training and for the submission:

`candidate_features(lib, analog_tanimoto, analog_sims, analog_distance, fp_raw, mass_error, target_mass, n_spectra, params) -> pd.DataFrame`

Inputs are the per-molecule arrays `class2eval.PreparedMolecule` / `channel2.rank_evidence`
already compute. Fixed column order, stored in the model file and checked on load. Columns:

| group | feature |
|---|---|
| candidate | `lib` (library similarity, 0 if none), `mass_error_ppm` |
| candidate, analogs | `analog_score` (shipped definition: max Tanimoto x sim^sim_power in the shipped window), `best_analog_tanimoto`, `sim_of_best_tanimoto_analog` |
| candidate, FPNet | `fp_raw` (f.z), `fp_z` (standardized within molecule), `fp_rank` (rank within molecule, 1 = best) |
| candidate, relative | `fp_gap_to_max`, `analog_gap_to_max` |
| candidate | `formula_score` (the shipped `combined_score` without the gate bonus) |
| molecule | `n_candidates`, `n_spectra`, `target_mass`, `max_analog_sim`, `max_lib` |

No NaN: missing FPNet logits give `fp_* = 0` and `fp_rank = n_candidates`, as the formula
treats them (`fp_z = None` -> term dropped).

### 4.2 `src/ranker.py`

- `train(features, labels, groups, params, num_boost_round) -> Booster`
- `save(model, path)` / `load(path)` (text format; `load` checks the stored feature list
  equals `ranker_features.FEATURES`, else `ValueError`).
- `order_candidates(model, features, lib, gate_tau, mass_error) -> np.ndarray`: gated
  candidates (`lib >= gate_tau`) first by `lib` descending, then the rest by model score
  descending, ties by smaller mass error.

Fixed hyperparameters (no grid search): `num_leaves=15`, `min_data_in_leaf=50`,
`learning_rate=0.05`, `feature_fraction=0.8`, `lambdarank_truncation_level=25`,
`seed=config.RANDOM_STATE`; rounds by early stopping inside CV (Section 5).

### 4.3 Training table: `scripts/build_ranker_dataset.py` (offline, local CPU, run by the user)

1. Held-out set H = `tuning` ∪ `report_b` ∪ `report_a` ∪ `internal_val_np`, where
   `internal_val_np` = `internal_val` structures that are in COCONUT and have at least one
   spectrum in a natural-product library (`class2eval.TUNING_LIBS`; every
   `enveda-np-examples` structure is already in `report_a`). One reference library and one analog index are built without any
   spectrum of H (Class-2 condition for all of them at once). Leak check: zero exact
   inchikey14 self-matches (`class2eval.check_no_leaks`).
   *Cost of the global exclusion:* the reference set loses ~5% of structures relative to the
   test-time reference; accepted, recorded in the notebook.
2. Pool exclusions as in the harness (`class2eval.pool_exclusions(H, pool)`: a held-out truth
   counts as in-pool only through COCONUT, never through the train-structure half of the pool).
3. FPNet R1+R2 logits (views `s_ctr_aug` single + `m_ctr_aug` merged, averaged, as the shipped
   kernel) on CPU for every query draw.
4. Query spectra sampled to the test's spectra-per-molecule distribution
   (`class2eval.sample_query_rows`, test counts), **5 draws** (seeds 0-4); each (molecule, draw)
   is one group. Query rows come from the libraries that define each cohort: `TUNING_LIBS` for
   `tuning` and `internal_val_np`, `REPORT_B_LIBS` for `report_b`, `enveda-np-examples` for
   `report_a`. Realized mean spectra/molecule reported next to the test's 3.03.
5. Groups whose truth is not among the candidates are dropped from training (recorded as a
   recall figure, ~2-3% expected). Gated candidates are kept in the table with a flag but are
   excluded from the lambdarank groups.
6. Output `data/processed/ranker/`: one parquet per cohort with features, `label`,
   `molecule`, `draw`, `cohort`, `gated`; plus a JSON with the build parameters and counts.

Tested first on a reduced scratchpad sample that includes the worst hub molecule.

### 4.4 Changes to existing code

- `channel2.rank_evidence(..., model=None)`: without a model the order is **identical** to
  today's (pinned by a test); with a model it builds `candidate_features` and calls
  `ranker.order_candidates`.
- `channel2.predict_channel2` and `submission.build_channel2_submission` pass a
  `ranker_path`; a given path that does not exist raises `FileNotFoundError` (never a silent
  fall-back to the formula, same rule as the FPNet weights).
- `channel2.candidate_arrays(...)`: the per-candidate arrays (`lib`, Tanimoto to the restricted
  analogs, their sims and distances, raw `f.z`, mass error) computed once, shared by the model
  path of `rank_evidence` and by the dataset builder, so both see identical inputs.
- Evaluation helpers (folds, per-group RR, OOF cross-validation, paired deltas) live in a new
  `src/ranker_eval.py` rather than in `class2eval`.

## 5. Validation (notebook `notebooks/06_ranker.ipynb`, Spanish, 4-part format; user runs cells)

**Step 1a — CV on the clean cohorts (tuning + report_b, 2,000 molecules).** 5-fold GroupKFold
by inchikey14 (all draws of a molecule in one fold; groups factorized to integers before
GroupKFold, per the `np.isin` object-dtype lesson). Out-of-fold RR@25 per molecule, averaged
over draws, vs the shipped formula on the same candidates; paired bootstrap CI.
- **Control (must pass before anything else is read):** the `formula_score` column, scored
  through the ranker's own evaluation path (`ranker.order_candidates` + `ranker_eval.group_rr`),
  reproduces **exactly** the RR that the independent `class2eval.channel2_rr` computed for the
  same group at build time (stored as `formula_rr`). Otherwise stop: the plumbing is wrong.
  (A LightGBM model on `formula_score` alone is not used as the control: histogram binning
  and small trees create ties, so it cannot reproduce the formula by construction.)
- **Filter:** the ranker is not submitted if its CI is entirely below 0.

**Step 1b — does `internal_val_np` help?** Same folds; in each fold, train with and without
`internal_val_np` added to the training part; evaluate only on the held-out clean fold. Keep
it if the paired delta (with - without) has a mean > 0; otherwise drop it. The result and its
CI are recorded whichever way it goes.

**Step 2 — learning curve (phase-2 trigger).** OOF RR training on 25 / 50 / 100% of the
training molecules of each fold (with the step-1b choice). If the 50 -> 100% paired gain has a
bootstrap CI entirely above 0 (still clearly rising), write a phase-2 proposal
(K-fold FPNet retrain for out-of-sample scores on all train, GPU hours stated against the
quota). If flat, no phase 2.

**Step 3 — report A, single look.** Final-configuration ranker trained on the clean cohorts
(and `internal_val_np` if kept) vs the formula on report A (5 draws). Filter only, same rule
as step 1a. Nothing is tuned on it.

**Step 4 — final model.** Trained on all selected training molecules and draws with
`num_boost_round` = median best iteration of step 1's folds. Saved to
`models/ranker/ranker_r1r2.txt` with its feature list.

**Step 5 — LB.** Kaggle: model file in a new private dataset `alherma7/casmi2026-ranker`,
new `casmi2026-src` version, kernel `RUNS` entry `r1r2_ranker` (CPU). Rehearsal checks: the
Kaggle LightGBM loads the model; scores equal the local ones on a few molecules; the CSV is
valid. Pre-registered prediction written in README; submit only with the user's OK (link
shared); adopt if > 0.319. Record LB delta / local delta (report A) as the policy asks. No other
change rides on this submission (e.g. the tautomer-key dedup stays separate).

## 6. Tests (TDD, `tests/test_ranker_features.py`, `tests/test_ranker.py`, additions to `tests/test_channel2.py`)

- `rank_evidence` without a model returns exactly today's order (randomized molecules).
- With a model, gated candidates come first in the same order as today.
- Features: deterministic, no NaN, fixed column order; missing FPNet handled; a model saved
  with a different feature list raises on load.
- Save/load round trip gives identical predictions.
- Synthetic groups with an obvious signal: the trained ranker puts the truth first.
- Missing ranker file raises `FileNotFoundError`.
- `formula_score` equals `channel2.combined_score` without the gate bonus.

## 7. Out of scope

Removing the library gate (possible later submission); K-fold FPNet retrain (phase 2, only if
step 2 triggers it); new chemistry features (in-silico fragmentation, disputed on the forum);
membership/fame priors; Class 3; the tautomer-key dedup (separate cheap fix).
