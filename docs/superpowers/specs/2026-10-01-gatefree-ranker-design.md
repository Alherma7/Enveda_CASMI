# Gate-free ranker with per-spectrum library evidence (Özer study, step 2) — design

Date 2026-10-01, branch `gatefree-ranker`. Approved in chat (approach A). Source of the ideas:
`docs/research/2026-09-30-ozer-ranker-study.md` section 3 step 2, and Özer's `engine.py` (library block lines
261-305, interactions 451-455), read as reference only — reimplemented in our code (learn, don't copy; credit in
README/commits).

## 1. Goal and success

- Close part of the gap between our shipped 0.317 (formula R1+R2 v=4, gate 0.8) and Özer's ranker-based 0.354.
- **Adoption:** pre-registered LB ≥ **0.325** (≈ one LB SE above 0.317). **Target:** ≥ 0.34.
- Every submission needs the user's explicit OK and a prediction written in `docs/decision-log.md` first.
- Everything else (code, local real-data runs, private Kaggle dataset/kernel versions) is autonomous
  (memory `project_casmi2026_gatefree_ranker_authorization`).

## 2. Why this should work where our rankers failed

The study's H1: our rankers learned "library hit below the gate = wrong" from Class-2-only tables, which sinks real
Class-1 truths on the test (46% of test-like Class-1 truths are below 0.8). Our only library signal is the
molecule-level **max** similarity, which cannot tell a consistent Class-1 match from a chance isomer hit. Özer keeps
per-spectrum scores and summarises them (consistency across spectra and adducts), ranks **all** candidates, and
trains on Class-1 and Class-2 regimes together, so the base rate "a library match at 0.6 is right" is learned from
data instead of being 0 (Class-2 only) or forced by a gate.

## 3. Components

### 3.1 Per-spectrum library scores (`src/channel1.py`)

- New `predict_channel1_per_spectrum(query_df, library, ...)` returning, per `molecule_id`, a list of
  `(inchikey14, spectrum_position, entropy_score, same_adduct)`; same cleaning, window and similarity as
  `predict_channel1` (entropy arm, 8.5 ppm). `predict_channel1` becomes a reduction of it (max per key), so the
  existing output is provably unchanged (test: equality on fixtures and on a real smoke sample).
- `same_adduct`: the reference row's adduct equals the query row's adduct (`ReferenceLibrary` gains an `adduct`
  array).
- No cosine variant (Özer's `lib_cos`): it needs a second, non-entropy-weighted library; YAGNI.

### 3.2 Library aggregate features (`src/library_features.py`, pure)

From the per-spectrum scores of one molecule and its candidate keys (n_q = number of query spectra):

| feature | definition |
|---|---|
| `lib_mean` | sum over query spectra of the candidate's best score in that spectrum / n_q (0 where no hit) |
| `lib_top3` | mean of the candidate's 3 best per-spectrum scores (zeros pad) |
| `lib_nspec` | log1p(fraction of query spectra with a hit) |
| `lib_same_adduct` | max score over same-adduct hits |
| `lib_rank` | rank of `lib` (max) in the group, normalised to (0, 1], 1 = best; 0 for lib = 0 |
| `lib_gap` | `lib` − group max |
| `lib_x_fz` | `lib` × (1 − normalised FPNet rank) |
| `agree_lib` | 1 − normalised FPNet rank of the group's library-best candidate (group constant; 0 without hits) |
| `agree_analog` | same for the analog-best candidate |
| `tan_zero_shift` | max Tanimoto of the candidate to analogs whose neutral mass is within 0.01 Da of the target |

`lib` and `max_lib` already exist (`ranker_features.FEATURES`) and stay. The function is called by both the table
builder and the submission (through `channel2.candidate_arrays`), as the evidence block already is.

### 3.3 Feature set

`FEATURES` (16) + `EVIDENCE_FEATURES` (12, step 1: fragmentation, FPNet views) + `LIBAGG_FEATURES` (10, above) =
38. `ranker.load` keeps accepting any subset of what the code computes.

### 3.4 Training tables (`scripts/build_ranker_dataset.py`, new flag `--libagg`)

- **Class 2** (as now): tuning + report_b + internal_val_np + report_a, every spectrum of the held set removed from
  references and analogs, truth kept only if a COCONUT pool entry; 5 test-like draws; FPNet logits out of sample.
- **Class 1, existing condition** (`--condition class1`): tuning + internal_val_np + report_a, query from the
  molecule's biggest query library, other libraries kept.
- **Class 1, test-like (new `--condition class1_tims`)**: the 2,288 structures with enveda-180 (timsTOF) spectra
  **and** spectra from another instrument (measured 2026-10-01: 2,155 in FPNet train, 107 internal_val, 26 tuning,
  0 in report A/B). Query = their enveda-180 rows; references = every other row (so only non-timsTOF references of
  the truth remain). FPNet logits in sample — correct for Class 1, whose test molecules are FPNet training
  structures too. Report the truth-lib distribution (prior measurement: median 0.792, 46% ≥ 0.8) as a sanity check.
- All tables keep **all** candidate rows (gated ones included) and the `lib`-bearing truth rows. The Class-2
  assertion "no truth row is gated / has lib > 0" stays.
- **Report A (np-examples) is never used for training or model choice**: only as the final single-look filter.

### 3.5 Model and training (`scripts/train_ranker_gatefree.py`)

- LightGBM lambdarank, binary label, num_leaves 63, lr 0.03, feature_fraction 0.7, bagging 0.8, min_data 40,
  truncation 30 (Özer's published defaults; ours were 15 leaves / lr 0.05).
- Training groups: Class 2 (tuning, report_b, internal_val_np) + Class 1 (tuning, internal_val_np, class1_tims).
  Regime weight as group weight, Class 1 : Class 2 total weight = **16 : 45** (study's estimate, unverified);
  sensitivity at 1 : 2 and 1 : 4 reported, not used to choose unless 16:45 fails the filters.
- 5-fold CV grouped by molecule (a molecule in both regimes stays in one fold); rounds fixed at the CV median best
  iteration; final model = bag of 5 seeds on all training groups.

### 3.6 Ordering (`src/ranker.py`)

- New `order_candidates_free(scores, mass_error)`: model score descending, ties by smaller mass error. No gate.
- `uses_libagg(model)` selects it (and the libagg block) in `submission.build_channel2_submission`, the same way
  `uses_evidence` selects the pinned ordering today.

### 3.7 Local filters (decide whether to submit; never the adoption)

1. **Plumbing:** a "model" returning `formula_score` through the free ordering reproduces the formula's per-group RR
   on every group where the formula has no gated candidate (gated ones differ by construction; count reported).
2. **Equivalence:** `predict_channel1` output unchanged; libagg features identical between builder path and
   submission path on a real smoke sample (as `scripts/diag_submission_path.py` did).
3. **Per-regime OOF table** (Özer's `cv_report` style): ranker − formula on Class 2, Class 1 (existing), Class 1
   (tims), molecule-level paired CI. **Required:** Class 1 (tims) ≥ −0.005 and Class 2 > 0 with CI > 0.
4. **Library response:** on Class-1 tims OOF rows, mean model score is non-decreasing across `lib` bins at fixed
   `max_lib` bins (monotone sanity, report only, no constraint imposed).
5. **Report A single look** (final bag): A1 and A2 each split into "library-hit top-1" and "no library-hit top-1"
   groups. **Required:** A1 ≥ −0.005. A2 reported, read as an upper bound (learned models over-predict there).

If 3 or 5 fails at 16:45, try the sensitivity weights once; if still failing, stop and report — no submission.

### 3.8 Submission

- Ranker files + self-check samples in the private dataset `alherma7/casmi2026-ranker` (new version); kernel
  `alherma7/casmi2026-fpnet-submission` with `RANKER = [gatefree bag]`, `RUN = "r1r2"`, re-pushed (it is still
  v20 = bag4).
- Pre-registered prediction and the 0.325 rule written before the user's OK. One submission; if ≥ 0.325, adopt
  (kernel keeps it) and record; else `RANKER = None` and record.

## 4. Testing

TDD for every `src/` change: per-spectrum Channel 1 (reduction equality, adduct flag, empty spectra), library
aggregates (hand-computed small groups, no hits, single spectrum, ties), free ordering, `uses_libagg`, builder
condition `class1_tims` on a reduced parquet (query rows only enveda-180, references exclude them, no truth
removed). Smoke runs only on reduced parquets (never the real train in smoke tests); real builds on the real file.

## 5. Compute and risks

- CPU only. Table rebuilds (Class 2 four cohorts, Class 1 three cohorts, Class 1 tims) ≈ 3-5 h total with the
  resumable builder; RAM ceiling ~5.4 GB (the builder already chunks by mass).
- Risk: per-spectrum lists blow up memory on hub windows → store only hits with score > 0, per chunk.
- Risk: the 16:45 regime mix is unverified → sensitivity reported, filter 3 guards Class 1.
- Risk: Class-1 tims groups are drug-like enveda-180 molecules, not natural products → the per-regime table also
  reports Class 1 (existing NP condition) separately.
- Not in scope: Class-3 generation, ISDB as a library, PubChem, cosine library variant, cross-encoder.
