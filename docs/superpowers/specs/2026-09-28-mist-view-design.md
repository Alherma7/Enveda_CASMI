# MIST as a second spectrum -> fingerprint view — design

Date: 2026-09-28. Branch: `mist-view`. Status: approved in chat, section by section.

## 1. Goal and success criterion

Add the pretrained MIST encoder (Goldman et al. 2023; checkpoint `mist_msg.pt` released with
FRIGID, trained on MassSpecGym) as a second opinion next to the shipped FPNet R1+R2 views, to
separate the true structure from same-formula isomers in Class 2 (~95% of the remaining gap per the
forum's oracle decomposition). Forum signal: one team (alex chilton, #224) reports "a little
traction" with MIST, no numbers.

**Question this answers:** does MIST add information FPNet does not have? **Success = public LB >
0.317 + 0.002** (shipped R1+R2 v=4 plus the measured resolution of our deterministic pipeline) in
one submission whose only change is the FPNet term. Prediction written in README before
submitting; result recorded whatever it is.

## 2. Decisions taken in chat

1. **Path B (user, 2026-09-28):** first measure whether MIST helps using the published weights as
   they are; in parallel ask the host whether they are prize-eligible (Section 7). If MIST helps
   and the answer is no, the follow-up is path A: train the MIST architecture ourselves on
   `train.parquet` (separate spec).
2. **Combination = average of views (user):** the FPNet term becomes `v * mean(z_FPNet, z_MIST)`
   with the shipped v = 4; no new free parameter, one submission. A separate weight
   (`... + v * z_FPNet + w_m * z_MIST`) is a later LB sweep, only if this one helps.
3. The library gate, `w`, the pool and the analog channel are unchanged. No GPU: the kernel stays
   on CPU.

## 3. Facts the design rests on (read from FRIGID's code, `coleygroup/FRIGID`)

- The MIST encoder predicts a **4096-bit radius-2 Morgan fingerprint** (RDKit
  `GetMorganFingerprintAsBitVect(mol, 2, nBits=4096)`, `src/mist/data/featurizers.py`), not the
  FPNet bit set. The pool needs its own Morgan-4096 fingerprints.
- Input = the spectrum's peaks **annotated with subformulas** of a root (precursor) formula plus
  the ion type (`frags`, `intens`, `ions`, `root_form`, `root_ion`); FRIGID reads them from JSON
  files produced offline by ms-pred's subformula assignment. The test has no formula, but every
  candidate has one: MIST runs once per distinct candidate formula in the molecule's window.
- **Positive mode only:** `ION_LST` = [M+H]+, [M+Na]+, [M+K]+, [M-H2O+H]+, [M+H3N+H]+ ([M+NH4]+),
  [M]+, [M-H4O2+H]+. Negative-mode spectra (~16-20% of test rows) cannot be used.
- Licences: FRIGID code **Apache 2.0** (vendoring allowed with attribution); the checkpoint
  archive on Zenodo (record 19685145, `frigid_pretrained_checkpoints.tar.gz`, 2.8 GB) is
  **CC BY-NC 4.0** — hence the host question.
- MassSpecGym contains MoNA / MassBank / GNPS spectra, the libraries where our report cohort
  (np-examples structures) also lives: **local numbers are contaminated** and can only filter;
  only the LB measures MIST cleanly.

## 4. Components and data flow

### 4.1 Offline preparation (user's machine, once) — `scripts/build_mist_assets.py`

1. Extract only the MSG MIST encoder checkpoint from the tar (exact member path found when
   listing the archive) to `models/mist/mist_msg.pt`.
2. For every pool structure (same row order as `pool.parquet`): neutral molecular formula
   (RDKit `CalcMolFormula` on the pool SMILES) and packed Morgan-4096 fingerprint (the exact
   RDKit call above). Structures RDKit cannot parse get an empty formula and a zero fingerprint
   (never scored by MIST). Output `data/processed/pool/mist_formula.npy` (object/str) and
   `data/processed/pool/fp_morgan4096.npy` (uint8, 512 bytes/row, ~370 MB).
3. Private Kaggle dataset `alherma7/casmi2026-mist` = checkpoint + the two arrays; `casmi2026-src`
   re-versioned after any `src/` change.

### 4.2 `src/mist_view.py` (new)

- **Vendored encoder:** the minimum of FRIGID's `src/mist/models` + formula featurisation needed
  to load `mist_msg.pt` and run a forward pass, with an Apache 2.0 attribution header. No training
  code, no FRIGID/ms-pred package dependency; only torch/numpy/RDKit (present in the Kaggle image).
- **`annotate(mz, intensity, root_formula, adduct, tol)`**: assigns each peak the subformulas of
  `root_formula` (+ ion) within tolerance, following ms-pred's assignment rules (tolerance, peak
  cap, intensity normalisation copied from its defaults); returns the encoder's input dict, or
  None if no peak is annotated.
- **`molecule_predictions(model, rows, formulas)`** -> {formula: mean fingerprint probabilities
  over the molecule's usable spectra}. Usable = positive mode, adduct in `ION_LST`, at least one
  annotated peak. Formulas with elements outside MIST's element set, or with no usable spectrum,
  are absent from the result.
- **`candidate_scores(pred_by_formula, cand_formulas, cand_fps)`** -> cosine(prediction of the
  candidate's own formula, candidate Morgan-4096 fingerprint), NaN for candidates whose formula has
  no prediction.

### 4.3 Channel 2 change (`src/channel2.py`, `src/submission.py`)

- `z_MIST` = `channel2.standardize` over the candidates that have a MIST score.
- FPNet term: candidates with both views use `v * mean(z_FPNet, z_MIST)`; candidates without a
  MIST score keep `v * z_FPNet`. With no MIST at all the code path is **identical** to today
  (bit-for-bit order of the 0.317 submission).
- `submission.build_channel2_submission` gains optional `mist_checkpoint` / `mist_assets` args;
  absent = today's behaviour. Kernel `kaggle/fpnet_submission`: `MIST = True/False` switch.

## 5. Validation (notebook `notebooks/07_mist.ipynb`, Spanish, 4-part format; user runs cells)

Filters only (Section 3, contamination). Each pre-registered before running:

1. **Equivalence (hard stop):** for 20 real spectra, our vendored encoder and FRIGID's own code
   give the same output (max abs diff < 1e-5); our `annotate` matches ms-pred's subformula
   assignment on the same spectra (same peak -> formula labels). Any mismatch -> stop and fix.
2. **Does MIST work on our spectra (hard stop):** on report A in the Class-2 condition (the
   report-A harness of notebooks 04/05: `class2eval`, 5 test-like draws; the ranker tables lack
   candidate keys, so they are not reused), MIST-alone ordering must beat mass-only ordering
   with a paired CI > 0. Report MIST-alone next to FPNet-alone MRR as context (not a gate).
3. **Send filter (usual rule):** the combined formula vs the shipped formula on report A in both
   conditions (A2 = Class 2, A1 = Class 1): do not send if either paired CI lies entirely below 0.
4. **Coverage and runtime:** share of molecules with a MIST score (report A and the visible test
   file, noting the visible test is an `enveda-180` dummy); CPU seconds per molecule, projected to
   the hidden test (must keep the kernel far under 9 h).

## 6. Tests (TDD)

- `tests/test_mist_view.py`: `annotate` on hand-built cases (known formula, peaks at exact
  subformula masses + one unexplainable peak; negative-mode and unknown-adduct rows rejected);
  packed Morgan-4096 round-trips to RDKit's bit vector; `candidate_scores` = cosine with NaN for
  missing formulas; checkpoint loads and outputs 4096 probabilities in [0, 1] (skipped if the
  checkpoint is absent).
- `tests/test_channel2.py`: without MIST, order identical to today's formula on a fixture; with
  MIST, candidates lacking a MIST score keep `v * z_FPNet`; mean of views as specified.
- Kernel self-check: expected MIST outputs for 20 fixed spectra shipped in the dataset and
  compared in Kaggle before predicting (as for the ranker).

## 7. Host question (user posts it; draft)

> Title: Eligibility of the MIST encoder checkpoint released with FRIGID (CC BY-NC 4.0)
>
> Thanks for the earlier answer that MassSpecGym and models trained on it and released with
> permissive licenses are fair game. The FRIGID authors (coleygroup/FRIGID, code Apache 2.0)
> publish a MIST encoder checkpoint trained on MassSpecGym, but the checkpoint archive on Zenodo
> (record 19685145) is licensed CC BY-NC 4.0. Would a prize-eligible solution be allowed to use
> that checkpoint (downloaded from Zenodo into a private Kaggle dataset and used at inference
> only), given that the winning solution must be released under MIT? If not, is retraining the
> same (Apache 2.0) architecture on train.parquet the expected route?

## 8. Out of scope

- Training or fine-tuning MIST (path A, own spec if needed).
- A separate MIST weight or any v re-tuning (LB sweep after this submission, if it helps).
- Negative-mode MIST, MIST-CF formula prediction, the `mist_canopus.pt` checkpoint.
- Changes to the gate, pool, analog channel or FPNet views.
