# Sub-project B: spectrum -> fingerprint model (FPNet) as a Channel 2 term — Design

Date: 2026-09-24. Status: approved in conversation (Parts 1-5), pending review of this
written spec. Parent design: `2026-09-23-channel2-analog-retrieval-design.md` (sub-project
list: A done, **B = this**, C = learned combiner).

## 0. Why, and what this is not

Channel 1 + 2 scores **0.245** on the public LB (Channel 1 alone 0.151); the LB top is
0.417 and the public top-1 notebook 0.339. Forum evidence (two independent teams, see
project memory "top solution") puts ~95% of the remaining gap on same-formula isomer
discrimination, which mass and analog propagation cannot separate by construction. In the
public 0.339 pipeline the step 0.266 -> 0.339 came from a spectrum -> fingerprint
Transformer ("FPNet").

**Approach chosen (user, 2026-09-24): "base + challenger".** Train the known FPNet
architecture ourselves on leak-free data as the base; one state-of-the-art challenger
(DreaMS or MIST, after confirming licence and code) replaces it later only if it beats it
on this harness. The challenger is **not** part of this spec.

**Public FPNet weights: reference only (user decision).** Only its inference code is
public (`discussion/SOLUTIONS/0-339-top-1-4-channel-transformer-analog-ensemble.ipynb`);
its training recipe and data are unknown and almost certainly include every train
structure, so it cannot be measured leak-free offline. It is used for one LB reference
submission, after ours (Section 5).

**Integration (user choice, option 1 of 3):** FPNet is one more term in Channel 2's
existing score; nothing else changes. Out of scope: a learned ranker (sub-project C),
PubChem in the pool (second lever, see README 2026-09-24 pool-recall entry), a
multi-spectrum "merged" model, re-tuning Channel 2's other parameters.

## 1. Data and evaluation cohorts

| Cohort | Content | Use |
|---|---|---|
| **Tuning** | Channel 2's 1,500 NP-library molecules (`class2eval.tuning_cohort`), Class-2 condition; plus its deduplicated Class-1 condition (`dedup_class1_references`, 613 queryable) | choose `v` only |
| **Report A** | the 250 `enveda-np-examples` molecules (only timsTOF NP sample); Class-2 condition and Class-1 condition (other libraries' references kept) | one final check; already looked at for tau, never for FPNet; nothing is chosen on it |
| **Report B (new)** | 500 molecules drawn once (seeded) from structures measured by **exactly one** of riken / massbank / msdial / mona **and** present in COCONUT (~1,855 eligible, notebook 03 section 9); Class-2 condition | one final check for the reviewer's bias concern (np-examples is well studied, 99.6% in COCONUT) |

- **FPNet training data** = all train rows whose `inchikey14` is not in Tuning ∪ Report A ∪
  Report B. An automated check asserts an empty intersection between training keys and
  every cohort's keys (test fails if one is planted).
- **Exclusion granularity: exact `inchikey14`, not similarity clusters** (the hidden test
  is absent from train but may have relatives in it). Every cohort result is also reported
  **stratified by the evaluation molecule's max Tanimoto to the training structures**
  (bins < 0.5, 0.5-0.7, 0.7-0.85, >= 0.85) so a gain that exists only for near-twins is visible.
- **Internal validation split:** 5% of training structures (by `inchikey14`, seeded),
  used only for early stopping and training curves.

## 2. Model and training

- **Fingerprint (`src/fingerprints.py`):** concatenation of Morgan r=2 (4,096 bits), Morgan
  r=3 (4,096), RDKit topological (2,048, maxPath 6) and MACCS (167) = 10,407 bits, then a
  **bit selection fitted on training structures only**: keep bits set in at least
  `min_count` training structures and not set in all of them; `min_count` chosen so about
  6,930 bits remain (the public model's size). The selected indices are saved with the
  weights. RDKit generators exactly as the public notebook (`rdFingerprintGenerator`).
- **Architecture:** the public FPNet unchanged: sinusoidal m/z and neutral-loss
  embeddings, 6 pre-norm Transformer blocks (d = 512, 8 heads, dropout 0.1), a global token
  from precursor mass / adduct / instrument family / collision energy / polarity, head on
  [CLS, mean-pool]. Peak preparation as the public `prep_peaks` (keep m/z <= precursor +
  1.5, floor 1e-3 of max, at most 128 peaks with per-50-Da diversity, sqrt intensities).
- **Training:** binary cross-entropy over the selected bits; AdamW, cosine learning-rate
  decay with warm-up, mixed precision, batch sized to the 8 GB RTX 4060. Stop on the
  internal-validation metric below. One seed for decisions.
- **Internal validation metric (each epoch):** besides BCE, the mean reciprocal rank of the
  truth among its pool candidates within ±8.5 ppm, ranked by `f · z` alone.
- **Per-spectrum model:** one prediction per spectrum; a molecule's spectra are combined
  by averaging logits `z` before scoring.
- **Memory:** spectra are preprocessed once into an on-disk compact store
  (`src/spectra_store.py`: float32 m/z + float16 intensity, 128 peaks, plus per-row
  metadata; ~2 GB) read by memory-map; structure fingerprints bit-packed (~240 MB train,
  ~630 MB for the 726,800-structure pool). Never hold train's spectral columns in RAM
  (machine pages past ~5.4 GB).
- **Where:** locally (RTX 4060). A short speed probe (a few hundred steps) runs before the
  long training and sets the epoch budget; Kaggle is the fallback if it does not fit, and
  is always used for inference in the submission.
- **One pre-registered extra experiment:** a second training **without `enveda-180`**
  (45% of spectra, drug-like chemistry; forum fine-tuning on timsTOF lowered the LB). The
  version that wins on the Tuning cohort's Class-2 MRR (at its own chosen `v`) is kept.
- **Workflow:** a small training run is prototyped in `notebooks/04_fpnet.ipynb`, run by the
  user, before graduating to `src/fpnet.py` + `scripts/train_fpnet.py`.

## 3. Integration into Channel 2

`score = lib + w · analog + v · fp_z`, where `fp_z` is the candidate's `f · z` **standardised
within the molecule's candidate set** (subtract the mean, divide by the standard deviation;
0 when the set has one candidate or zero spread). The confidence gate is unchanged
(`lib >= tau` first). `w`, number of analogs, `p`, `tau` stay at `channel2.SHIPPED_PARAMS`;
only `v` is tuned, over a grid that includes `v = 0` (today's Channel 2). The fast grid path
(`class2eval.PreparedMolecule` / `channel2_rr`) gains the per-candidate `f · z`, with a test
pinning fast == full ranking, as for Channel 2.

## 4. Rules (pre-registered)

**Choosing `v` (Tuning cohort only):**
1. Admissible: Class-1 delta (deduplicated condition) >= -0.005.
2. Among admissible, highest Class-2 MRR@25 (mean of 5 draws).
3. Ties: the smallest `v` whose Class-2 MRR is not significantly below the best, by a
   **paired bootstrap over molecules** (95% CI of the difference includes 0) — replacing the
   between-draw sd rule the review flagged.
4. If the chosen `v` is 0, B is recorded as negative and not submitted.

**Ship (report cohorts, looked at once, with `v` fixed):**

| Condition | Rule (paired per-molecule bootstrap, 95% CI of Channel 2 + FPNet minus Channel 2) |
|---|---|
| Report A, Class 2 | CI entirely above 0 |
| Report B, Class 2 | mean >= 0 and CI not entirely below 0 |
| Report A, Class 1 | CI not entirely below 0 |
| Leak check | training keys ∩ cohort keys = ∅ |

The 0.0118 "noise floor" is dropped (measured on another cohort and arm, per the review).

**Prediction before submitting:** from the measured deltas and a Class-2 share of 18-45%
(and ~17% Class 1), write the expected LB change in the README **before** the submission,
so the LB confirms or refutes the harness rather than being read after the fact.

## 5. Packaging and submission

- Private Kaggle dataset `casmi2026-fpnet`: weights + selected-bit indices + config.
- Pool fingerprints added to the pool dataset (`casmi2026-pool`, new version).
- Re-version `casmi2026-src` first (this also ships the pending SMILES fix `39723e6`).
- The Kaggle notebook uses the GPU if present; 400 molecules × ~3 spectra also fit on CPU.
- **Missing weights = hard error** (the public notebook silently falls back to 3 channels).
- Every push/submit is asked first, with the web URL shared.
- **Reference submission:** the public weights (with their `fp_bits.npy`) in the same
  formula and `v`-selection procedure, after ours; measures the gap to a tuned FPNet on the LB.

## 6. Testing

Unit tests: fingerprint length and determinism, bit selection fitted on training keys only;
peak preparation (precursor cut, 128 cap, ordering); model forward shapes; per-molecule
standardisation (edge cases: one candidate, zero spread); fast == full ranking with the new
term; leak check fires on a planted cohort key; Report-B sampler (single-library, COCONUT,
seeded, disjoint from Tuning and Report A). Smoke tests on a reduced sample only, never a
script over the full `train.parquet`. A speed probe before the long training.

## 7. Process rules carried over

- Validate the proxy against the real definition before deciding (project memory).
- Stress-test with skewed real data and matching dtypes (hub molecules, object-dtype keys).
- The user runs notebooks; Claude fills findings in Spanish, four-part format.
- Report sampler realised spectra/molecule next to the test's 3.03, 5 draws.
