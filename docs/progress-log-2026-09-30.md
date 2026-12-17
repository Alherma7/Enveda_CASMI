# Progress log (frozen 2026-09-30)

This was the project's `README.md` until 2026-12-17. It is the detailed
build log of the channels, the fingerprint nets and the first rankers, with
every pre-registration and negative result of that period. It stops on
2026-09-30; everything after that date is in `decision-log.md` and the sheets
in `research/`. Kept verbatim; the current `README.md` is the short version.

## CASMI 2026 — Molecule ID from Mass Spectra

Kaggle competition project: predict up to 25 ranked candidate 2D structures (SMILES) per
test molecule from its LC-MS/MS spectra, scored by MRR@25. See
`docs/superpowers/specs/2026-09-17-casmi-molecule-id-design.md` for the full design and
`RESOURCES.md` for sourcing. Implementation plans live in
`docs/superpowers/plans/`; the Kaggle submission notebook and upload steps in `kaggle/`.

> **Project closed (2026-12-14).** Final result: public LB 0.369, **private 0.332, rank 4,819 of 7,276**
> (1st: 0.509). The post-competition retrospective — what worked, where we went wrong, what the winners
> did instead, and the lessons that transfer — is in [`docs/index.html`](docs/index.html).

> **Status while the competition was live (2026-10-13):** this file is a frozen log up to 2026-09-30. The reference submission is kernel v35,
> public LB 0.359. The live summary is section 0 of `docs/decision-log.md`; the plan is
> `docs/research/2026-10-12-status-and-plan.md`; each experiment has its sheet in `docs/research/`.

## Progress log

- **Task 1-2**: Set up `casmi2026` conda environment (RDKit 2026.03.3) and downloaded
  competition data (`data/raw/train.parquet` ~2.5M rows/18 cols, `test.parquet` 1,213
  rows/12 cols).
- **Task 3**: `src/config.py` — project paths, constants, and the adduct mass-delta table.
- **Task 4**: `src/data.py` — `load_raw_data`, and `split_by_inchikey14` (leakage-safe
  grouped K-fold split).
- **Task 5**: `src/features.py` — `neutral_mass` (precursor m/z -> neutral monoisotopic
  mass via the adduct table).
- **Task 6-7**: `src/evaluate.py` — MRR@25 metric and paired statistical significance
  gate for comparing channel changes.
- **Task 8**: `notebooks/01_eda.ipynb` — re-derived 5 numeric claims from the community's
  EDA write-ups (`discussion/EDA/`) against the actual downloaded data, plus a
  tier-simulation feasibility check:
  - **inchikey14 grouping**: qualitative claim confirmed directionally — median 6
    spectra/structure, 10.2% of structures span >1 `ingest_lib` in the real train set.
    Confirms `split_by_inchikey14` is required.
  - **Precursor peak presence**: measured 56.0% of test spectra (0.01 Da tolerance) —
    matches the community's ~56% claim almost exactly.
  - **Intensity-floor peak count**: measured medians 230 (raw) -> 52 (0.1% floor) -> 18
    (1% floor) — exact match to the community's claimed 230/52/18.
  - **Negative-mode collision-energy sign**: confirmed — `collision_energy_orig` is
    sign-flipped negative in negative mode (spot-checked via a 5-row sample, consistent
    with the community's claim), `collision_energy_ev` verified non-negative across all
    226 negative-mode rows. `collision_energy_ev` is the only column any channel should consume.
  - **Multi-adduct neutral-mass consensus**: the notebook's literal code (grouping by
    `molecule_id` with >1 non-missing neutral mass) measures median 0.0 ppm / 90th
    percentile 2.12 ppm — diverges from the community's claimed 1.3/3.1 ppm. Diagnosed:
    that grouping includes molecules with merely *repeated spectra of the same adduct*
    (trivial 0 ppm spread). Restricting to the 108 molecules with genuinely >1 distinct
    adduct (matching the community's own "108 of the 400 visible molecules" figure)
    reproduces median 1.29 ppm / 90th percentile 3.07 ppm — a close match. See the
    notebook's Finding 5 for the full write-up; any later code reusing this grouping
    pattern must filter on distinct adduct count, not row count.
  - **Tier-simulation feasibility**: a trivial placeholder rule applied to 400 sampled
    train structures (matching the test set's 400-molecule count) classifies 400/400
    (100%) as Tier-1-sim — expected for a rule that doesn't yet incorporate candidate-pool
    exclusion or COCONUT/PubChem reachability. Confirms the `inchikey14`/`ingest_lib`
    plumbing works end-to-end; the real tier-sim rule is deferred to the Channel 1 plan.
- **Channel 1 (library match) + tier-simulation harness — Tasks 1-9 of
  `docs/superpowers/plans/2026-09-18-casmi-channel1-tiersim.md` are done.** Prototyped and
  graduated `src/similarity.py`, `src/tiersim.py`, `src/candidates.py`, `src/channel1.py`
  (plus `src/dedup.py`, `src/evalsets.py`, `src/casmi2017.py`) in
  `notebooks/02_channel1_library_match.ipynb`, per the `structuring-ml-projects` skill's
  notebook-first graduation rule. Task 9 ran the plan's paired gate (spec Section 4.4) on
  the real `train.parquet`, tier1_sim vs. no reference, with near-duplicates collapsed
  first (plan amendment point 3):
  - **Cohort**: 3,000 structures sampled from fold 0's validation side, restricted to
    {riken, massbank, mona, msdial}; 11,974 query spectra (capped at 5/molecule, realised
    3.99, against the public test's ~3.03); reference = the rest of train, 2,044,800 rows.
  - **Harness sanity check passed**: tier1_sim share 80.97% equals the cohort's
    cross-library share 80.97% exactly (they are the same condition, so a mismatch would
    be a `label_tiers` bug), and matches the EDA's independently measured 80.7%.
  - **Near-duplicate correction**: 52.8% of tier1_sim molecules have a reserved reference
    spectrum that is a re-upload of their own query spectrum by the metric-free rule
    (70.7% by the cosine >= 0.99 sensitivity check). Collapsing them drops usable tier1_sim
    from **80.97% to 38.2%** of the cohort — i.e. more than half of this cohort's apparent
    Class-1 recall was the same measurement found twice.
  - **Gate result — entropy weighting beats plain cosine, and the gate PASSES.** MRR@25 on
    the 1,146 corrected tier1_sim molecules: **entropy 0.6995, cosine 0.6778**. Paired
    per-molecule delta **+0.0218, 95% CI [0.0128, 0.0307]** (t-interval), bootstrap CI
    [0.0130, 0.0307] over 10,000 resamples. Pre-registered pass rule (CI strictly above 0)
    met. Molecules with no surviving reference score 0.0330 in *both* arms — the
    tier1-vs-none separation the harness requires. (That floor is not 0 because MRR@25
    matches on the *tautomer-canonical* InChIKey14, so a different train `inchikey14` can
    still be a correct answer; see spec Section 1.)
  - **Report-only evaluation sets** (amendment point 2, never used for tuning): whole-train
    reference, entropy arm. `enveda-np-examples` **MRR@25 0.9309** (250 molecules),
    **0.9464** excluding its 35/80 eV-only rows (228 molecules) — optimistic, these are
    deliberately common compounds. CASMI 2017 "use B" **MRR@25 0.8362** (149 molecules)
    measured on a different instrument (Waters SYNAPT QTOF) from every train library, so
    Channel 1 does transfer across instruments.
  - **Runtime/footprint**: the whole of Task 9 completes in **10.2 minutes at a 3.3 GB RSS
    peak** on the user's 16 GB laptop. Getting there needed three fixes, each measured
    against the real file: never materialising the 6.05 GB of spectral columns
    (`data.load_metadata` + `data.load_rows_by_position`), prefiltering the reference to
    the 23.0% of rows a +-8.5 ppm query window can actually reach
    (`candidates.reachable_row_mask`, result-preserving), and hoisting `CosineGreedy` out
    of the pairwise call (1,084 us -> 28 us per pair).

- **Channel 2 candidate pool built (2026-09-23, `scripts/build_pool.py`, 89 s).** 726,800
  unique structures: 477,252 from COCONUT (738,827 rows; 261,571 duplicate keys after
  largest-fragment reduction, 4 unparsable) + 249,548 train structures not in COCONUT.
  7,702 charged and 2,081 multi-fragment entries (largest fragment kept), flagged not
  dropped. Keyed by **plain** InChIKey14 -- train's own convention (5,000/5,000 checked);
  the metric's tautomer-canonical key differs for ~4%, which broke truth matching in the
  first probe. Validation against the EDA: share of each library's structures whose pool
  entry comes from COCONUT = np-examples 0.996, riken 0.792, mona 0.811, msdial 0.804,
  massbank 0.635, gnps 0.373, enveda-180 0.000 -- matches EDA section 6 exactly.

- **Channel 2, first gate run (2026-09-23, `notebooks/03_channel2_analogs.ipynb` sections 2-5) --
  NEGATIVE for shipping.** Tuning (1,500 NP-library molecules, Class-2 condition, 5 draws,
  2.1 spectra/molecule realized; 912/1,500 truths not in COCONUT so the MRR ceiling is ~0.39):
  150-config grid picked analog window 200 Da, 100 analogs, **p = 1, w = 4** -- both at the
  grid edge; channel2 0.146 vs mass-only 0.090 vs Channel 1 0.000. Report cohort
  (`enveda-np-examples`, Class 2, pool recall 0.972): channel2 **0.392** vs mass-only 0.225
  vs Channel 1 0.000; gate passes (+0.392, CI [+0.351, +0.434]). **But the Class-1 check
  fails:** with np-examples' other-library spectra kept, Channel 1 0.911 vs Channel 1+2 0.819
  (delta -0.092, CI [-0.126, -0.059]) -- w = 4 lets analog evidence override confident
  library matches. Root cause is a design flaw: the tuning cohort was Class-2 only, so it
  could only ever push w up. Not shipped. The analog signal itself is real (+0.17 over
  mass-only on the report cohort).

- **Channel 2, second gate run (2026-09-23, report cohort's second look) -- NEGATIVE again.**
  Fixes after run 1: confidence gate `gate_tau`, Channel 1 library hits always kept as
  candidates (209/3,405 tuning molecule-draws had the truth outside the ±8.5 ppm pool window
  but found by Channel 1: -0.056), and a Class-1 condition added to tuning (681 molecules,
  Channel 1 0.883). Joint 900-config grid, pre-registered non-inferiority (Class-1 delta >=
  -0.005): 863 admissible; chosen 100 analogs, p = 1, **w = 16, tau = 0.95** (tuning: Class 2
  0.159, Class-1 delta -0.0004). Report cohort: Class 2 **0.448** (gate passes, CI [+0.406,
  +0.490]) but Class 1 **0.911 -> 0.755** (delta -0.156, CI [-0.193, -0.119]). Leading
  hypothesis (being checked): the tuning libraries' Class-1 references are ~half re-uploaded
  duplicates scoring ~1.0, so tau = 0.95 always fired there, while np-examples' genuine
  cross-lab matches score lower and fall under the gate -- the tuning Class-1 condition was an
  unvalidated substitute for test-like Class 1. Not shipped.

- **Channel 2, third gate run (2026-09-23, report cohort's third look, EXPLORATORY / post hoc,
  user-approved).** Diagnosis of run 2 confirmed the substitute failure: truths' Channel 1
  score >= 0.95 in 76% of tuning Class-1 cases (median 1.000, re-uploaded duplicates) vs 1.8%
  in np-examples (median 0.838). "Channel 1 hits first" (tau -> 0) is safe for Class 1 by
  construction but collapses tuning Class 2 to 0.058 (below mass-only 0.090). Tau curve on
  tuning (n=100, p=1, w=16): 0.95 0.1591, 0.90 0.1588, 0.80 0.1571, 0.70 0.1558, 0.60 0.1534,
  0.50 0.1457, 0.30 0.1198. Picked **tau = 0.80** (lowest within 1 sd of the best; rule chosen
  after run 2). Report cohort: Class 2 **0.440** (CI [+0.398, +0.482]); Class 1 **0.911 ->
  0.860** (delta -0.052, CI [-0.079, -0.025]) -- still fails the strict no-regression rule.
  Expected-value argument (not the pre-registered rule): Channel-1-only LB 0.151 implies ~17%
  Class 1 in the hidden test; Channel 2 lowers the total only if Class 1 outnumbers Class 2
  by > 8.5x. Next: a test-like Class-1 tuning condition (dedup'd references or half of
  np-examples) so the strict rule can be met.

- **Second Kaggle submission (2026-09-23): Channel 1 + 2, public LB 0.245** (vs 0.151 for
  Channel 1 only, +0.094). Kernel `alherma7/casmi2026-channel2-submission` v1,
  `channel2.SHIPPED_PARAMS` (200 Da, 100 analogs, p = 1, w = 16, tau = 0.80), 17 min on
  the visible test. Confirms the expected-value case on the real hidden test, at about half
  the gain the report cohort suggested (~+0.19): with ~17% Class 1, +0.094 matches ~23%
  "effective" Class 2 -- fewer Class-2 molecules than the forum's ~45%, a weaker Channel 2 on
  the test than on np-examples, or both. This submitted version predates `39723e6` (pool
  SMILES overrode train SMILES for shared keys; 0.7% metric-key mismatch, expected LB
  effect ~0.001). Public top-1 notebook 0.339. LB top 5 on 2026-09-24: 0.417, 0.394, 0.394,
  0.388, 0.387 -- the gap to first place is ~0.17, far larger than anything the Class-1 /
  tau question below can move (~0.01 at most: -0.052 on ~17% of the test).

- **Channel 2 closed: deduplicated Class-1 condition (2026-09-24) -- NEGATIVE, tau stays 0.80.**
  `class2eval.dedup_class1_references` removed 3,486 of 11,696 tuning Class-1 references as
  re-uploads of the query (metric-free `src/dedup.py` rule); 628 of 700 molecules keep a
  genuine reference, Channel 1 drops 0.883 -> 0.816. Pre-registered proxy check against
  np-examples: true matches >= 0.95 **21.3%** (np-examples 1.8%, old condition 76%; limit
  15%) -- fails; median 0.846 (np-examples 0.838; limit 0.90) -- passes. So per rule 1 of
  notebook section 8, no re-tuning and no fourth look at the report cohort; `SHIPPED_PARAMS`
  stays. Untested suspicion (not applied, it would move the rule after seeing the result):
  the 1,984 references too short for the rule (< 7 peaks) likely carry most of the 21%.
- **Independent review of Channel 2 (2026-09-24, Opus, read-only): no code bugs.** Findings
  carried forward: the "2x" LB shortfall is within prior estimates (at the forum poster's own
  ~18% Class 2 the harness predicts ~+0.07; one LB number cannot split class mix from test
  difficulty); the report cohort is spent (3 looks) and easier than real Class 2; a future model
  must exclude evaluation structures from its own training data; the grid's tie rule uses the
  between-draw sd only. **Pool recall (notebook 03 section 9):** among NP-library structures
  meeting the Class-2 definition, COCONUT (= our pool) holds 99.6% of np-examples but only
  **46.1%** of single-library structures (51.7% without gnps; 74.8% for 3+ libraries). PubChem
  would add them at ~150x the candidate list (median ~5,800 in ±10 ppm, ~9,800 at 300-400 Da),
  and the public top-1 found raw PubChem hurt. Decision: sub-project B (reranking) first, with
  a single-library cohort in its harness; a filtered PubChem pool is the second lever (build on
  Kaggle if it does not fit locally).
- **Sub-project B (FPNet) data prepared (2026-09-24, branch `subproject-b-fpnet`).** Frozen
  cohorts (`data/processed/fpnet/cohorts.json`): tuning 1,500, report A (np-examples) 250,
  report B (single-library riken/massbank/msdial/mona structures in COCONUT) 500, FPNet
  training 259,882 + internal validation 13,678 structures (= 275,810 - 2,250, leak check
  passed). Target fingerprint: 6,929 bits selected from 10,407 on training structures only; 0
  of 726,800 pool structures without a fingerprint (94 s; the first run hit a uint64/int64
  cast bug in bit counting, fixed with a test). Spectra store: 2,539,608 rows in 97 s, 0.45%
  without usable peaks. Speed probe (RTX 4060, batch 256): 0.38 s/step, ~58 min per epoch
  over 2,310,532 training spectra.
- **FPNet trained and gated (2026-09-25, notebook 04 sections 4-7): NOT shipped by the rule.**
  Two 8-epoch Kaggle runs: `all` (internal window MRR 0.712 vs random 0.107) and
  `no_enveda180` (0.335; its internal validation is 65.5% enveda-180-only molecules, so biased).
  v selection on the tuning cohort (Class-1 delta measured vs v=0 = shipped Channel 2; vs
  Channel 1 no v was admissible, see notebook 04 section 6): `all` v=1, Class 2 0.157 -> 0.170,
  Class 1 +0.013; `no_enveda180` v=0.5 (0.165), `all` better by +0.0048 CI [0.0021, 0.0076].
  Report cohorts (single look, FPNet minus Channel 2): A Class 2 +0.006 CI [-0.014, 0.026]
  (fail), B Class 2 +0.012 CI [-0.003, 0.027] (pass), A Class 1 **-0.022** CI [-0.038, -0.008]
  (fail). Independent Opus review: no bugs. `channel2.SHIPPED_PARAMS` keeps v=0.
  **LB measurement per spec Section 5 (user, 2026-09-25): two submissions, ours `all` v=1 and
  the public reference weights (`prvsiyan/casmi26-fp-models-v2` `fp_single_s2.pt`, CC0) at the
  same v=1; `no_enveda180` is not submitted.** Pre-registered, written before submitting:
  (1) `all`: change vs 0.245 between **-0.003 and +0.002** (Class 2 share 18-45% x
  +0.006..+0.012, Class 1 ~17% x -0.022), indistinguishable from 0.245 at the ~0.006
  resubmission noise; a clearly higher LB (> +0.006) would mean the harness under-measures
  FPNet on the test. (2) public minus `all`: **> +0.006** means our training recipe is the gap
  (B2 = retrain); **within +-0.006** means the weights are comparable and the gap is in how
  FPNet is combined (B2 = combination, e.g. a Class-1-aware gate). Both carry `39723e6` (~+0.001).
  **Result (2026-09-25):** ours `all` v=1 = **0.269** public LB (+0.024 vs 0.245; kernel
  `alherma7/casmi2026-fpnet-submission` v1, ref 56553629): prediction (1) **refuted** -- the
  local harness (np-examples Class 1 at -0.022) under-measures FPNet on the test. Public
  weights (v2, ref 56554138) = **0.284** (+0.039 vs 0.245): public minus `all` = **+0.015**
  (> +0.006), so by rule (2) **our training recipe is the gap (B2 = retrain)**. The harness
  also under-measures Class 2: even at 100% Class 2 and zero Class-1 cost its best estimate
  (+0.012) is half the observed +0.024, so the failure is not only the Class-1 mix.
  `SHIPPED_PARAMS` still v=0 until the proxy failure is understood.
- **LB controls and v-probes, pre-registered (2026-09-26, plan
  `docs/superpowers/plans/2026-09-26-harness-diagnosis-and-fpnet-retrain.md` Task 0.2/2.2).**
  Reference: public `fp_single_s2.pt` v=1 = 0.284 (kernel v2). One change each:
  **P0** v=0 (same kernel, same datasets): 0.245-0.247 (0.245 + `39723e6`); outside
  [0.243, 0.249] means something besides FPNet changed -> stop and diff datasets.
  **P1** re-submit kernel v2 unchanged: exactly 0.284 if our pipeline is deterministic; any
  difference is our noise band, and later thresholds use max(|P1 - 0.284|, 0.002).
  **P2** v=2: the local Tuning curve (`all`: 0.1695 at v=1, 0.1689 at v=2) says <= 0.284; if
  the harness under-weights FPNet because local analog evidence is stronger than on the test
  (hypothesis H3), > 0.284 + band. **P3** v=0.5: local says slightly below 0.284 (Tuning 0.1667);
  expected between 0.245 and 0.284; H3 predicts clearly below 0.284.
  **P4** public s2 v=1 with the FPNet term off when the best library score >= 0.5
  (`fp_max_lib=0.5`): if the local Class-1 loss (-0.022 on np-examples) transfers to the test,
  > 0.284; if it does not (LB already showed no visible Class-1 damage), within the band of 0.284.
  **P5** public s2 + merged m1 (logits averaged; the public author measured +0.019 LB for this
  pair): > 0.284 + band, expected ~+0.01..+0.02.
  **Results (2026-09-26):** P1 = **0.284** (identical -> our pipeline is deterministic at LB
  resolution; band = 0.002). P0 = **0.245** (the whole +0.039 is the FPNet term). P2 (v=2) =
  **0.298**, P3 (v=0.5) = **0.276**: the LB optimum of v is above 1 while the local report A
  curve is flat between 1 and 2 (public_s2 0.4968 / 0.4974) -> H6 supported; the harness also
  under-weights v. **P6** (added, v=4): pre-registered: local A says v=4 < v=2 (0.4880); if the
  LB keeps rising, > 0.298 + 0.002. **Result: P6 = 0.303** (local A said lower than v=2; the LB kept
  rising). `SHIPPED_PARAMS` now v=4 with the public s2 weights (best measured, 0.303). Next
  probes (pre-registered): **P7** v=8 vs v=4 -- if the LB still rises, > 0.305; local A says
  lower. **P5** s2+m1 averaged at the best v vs s2 alone at that v -- author's +0.019; local A
  says ~0 (s2m1 - s2 = -0.0002 at v=1, +0.011 at v=2).
- **FPNet retrain runs, pre-registered (2026-09-26, plan Task 3.5).** R1 `s_ctr_aug` = our data
  and bits + the public recipe (window-contrastive K=63, augmentation, validation every 2,000
  steps on NP-only internal val, best-only saving, lr floor 0.02, beta2 0.98), 3 epochs, single
  view. Prediction on LB at the same v as the public reference: **R1 >= public - 0.006**; if R1 <
  0.269 (ours `all`) the recipe was not reproduced -> stop and diff recipes before R2. R2
  `m_ctr_aug` = R1 + merge augmentation (merge_p 0.6), fed merged; **R1 + R2 averaged > R1 by >=
  +0.006** (public: +0.019).
  **R1 trained (Kaggle `alherma7/casmi2026-fpnet-train-s-ctr-aug`, 3 epochs = 27,078 steps,
  2.9 h):** NP-only internal val hard-negative top-1 peaked at **0.659 at step 20,000** (then
  flat) -- the public author's ~20k peak. Local filter on report A
  (`scripts/filter_fpnet_on_report_a.py`): f.z-alone window MRR 0.492 (author's public: ~0.48);
  Channel 2 RR@25 at v=1 / 2 / 4 = 0.498 / 0.506 / 0.501 vs public s2 0.497 / 0.497 / 0.488 and
  ours `all` 0.446 / 0.438 / 0.396; R1 - public at v=4 +0.013 CI [-0.002, +0.029], R1 - `all`
  at v=1 +0.052 CI [+0.034, +0.071]. **Recipe reproduced locally.** LB prediction for R1 at v=4
  (the shipped v) vs public s2 at v=4 (0.303): **>= 0.297** (pre-registered rule), central
  guess ~0.303-0.31.
  **R2 trained** (`alherma7/casmi2026-fpnet-train-m-ctr-aug`, 27,078 steps, 3.3 h): best
  hard-negative top-1 0.668 at step 24,000. Report A filter (merged view): v=1 / 2 / 4 = 0.494 /
  0.508 / 0.507; **R1 + R2 averaged: 0.501 / 0.518 / 0.507**, R1+R2 - public s2 at v=4 **+0.019
  CI [+0.001, +0.037]** (the only configuration so far that beats the public weights locally with
  a CI above 0). LB predictions (vs public s2 v=4 = 0.303): R1+R2 v=4 > 0.305; R2's merged
  view adds over R1 alone (author: +0.019; local R1+R2 - R1 at v=4 +0.005).
  **Results (2026-09-27, kernel `alherma7/casmi2026-fpnet-submission` v7-v10):** R1+R2 v=4 =
  **0.317** (pred. > 0.305: pass; +0.014 over public s2 v=4, new best, **shipped**: kernel
  `RUN = "r1r2"`, `SHIPPED_PARAMS.v` stays 4). R1 alone v=4 = **0.303** (pred. >= 0.297: pass;
  equal to public s2 v=4 -> recipe reproduced on the LB). R2's merged view therefore adds
  +0.014 on the LB (pre-registered >= +0.006: pass; author +0.019; local report A only +0.005 ->
  the harness under-sizes it again). **P5** public s2+m1 v=4 = **0.307**: +0.004 over s2 alone,
  inside the ~0.006 noise band, below the pre-registered +0.01..+0.02 -> not supported for the
  public pair (while our R1+R2 pair gains clearly). **P7** public s2 v=8 = **0.299** (pred. > 0.305
  if the LB still rose: fail) -> public s2 curve v = 0 / 0.5 / 1 / 2 / 4 / 8 = 0.245 / 0.276 / 0.284 /
  0.298 / 0.303 / 0.299: optimum near v=4, flat between 2 and 8. P7 ran on a **CPU-only kernel**
  (`enable_gpu: false`; ~20 min total, FPNet ~45 s) after the GPU queue stalled; the submission kernel
  stays on CPU (no GPU quota, no P100/T4 question). **P8** R1+R2 v=2 (CPU), pre-registered: local
  report A says v=2 > v=4 (0.518 vs 0.507); switch `SHIPPED_PARAMS.v` to 2 only if > 0.317 + 0.005.
  **Result: P8 = 0.303** -> v stays 4 (R1+R2 loses 0.014 from v=4 to v=2, while local A said it
  gains 0.011: the harness again under-weights v, as with the public weights). Shipped: R1+R2 v=4,
  CPU kernel.
- **Not submitted separately: `39723e6` (train SMILES over pool SMILES).** Expected LB effect
  ~0.001, below the ~0.006 resubmission noise, so a dedicated submission could not measure it;
  it is covered by `tests/test_submission.py` and ships with the next submission -- **re-version
  the `casmi2026-src` dataset first** (see `kaggle/README.md`).
- **Sub-project C: trained ranker, pre-registered (2026-09-28, plan `2026-09-28-subproject-c-ranker.md`,
  notebook 06).** One change vs the shipped R1+R2 v=4 (0.317): the ungated candidates (library score < 0.8)
  are ordered by LightGBM lambdarank (`ranker_r1r2.txt`, 16 features, 100 trees, trained on tuning + report B
  + FPNet's internal-val NP molecules under the Class-2 condition) instead of the formula; same FPNet views,
  pool and gate. Local: plumbing control exact (2/10,150 groups differ, all exact float32 truth ties);
  5-fold CV on 1,948 clean molecules ranker − formula **+0.035 CI [+0.030, +0.041]** (formula 0.232); adding
  internal-val molecules +0.0046 CI [+0.0014, +0.0079] (kept); learning curve flat (100% − 50% +0.0019 CI
  [−0.0011, +0.0050] -> no phase 2); report A single look **0.514 -> 0.627, +0.114 CI [+0.089, +0.139]**.
  **Known risk, found after the report-A look:** trained only on Class-2 groups, where every candidate with a
  library hit is wrong, the model punishes library evidence below the gate: giving report A's truths a
  library score of 0.3-0.79 drops ranker RR 0.65 -> 0.10 (formula 0.53 -> 0.56-0.60). Class-1 test
  molecules whose truth scores 0-0.8 (about half of Class 1 by np-examples) are exposed. Submitted anyway as
  an LB measurement (user's call, 2026-09-28), followed by the same model without `lib`/`max_lib` so the
  pair isolates that cost. Prediction (wide, the harness does not size LB effects): LB between 0.29 and
  0.37, central ~0.33; adopt only if > 0.319.
  **No-lib variant, pre-registered before either LB score is known** (`ranker_r1r2_nolib.txt`, 14 features
  = the 16 minus `lib`/`max_lib`, 175 trees; notebook 06 section 7): CV no-lib − with-lib **−0.022 CI
  [−0.026, −0.018]** (library hits on wrong candidates are real Class-2 evidence), no-lib − formula +0.013 CI
  [+0.009, +0.018]; report A 0.586 (with-lib 0.627, formula 0.514); truth-lib probe monotone (0.60 -> 0.62,
  no collapse). Reading of the pair (same kernel, one change): **no-lib > with-lib** on LB => the Class-1
  below-gate cost on the test exceeds the Class-2 value of `lib` (keep no-lib, next: Class-1-aware training);
  **with-lib > no-lib** => the reverse; within ±0.002 => no measurable Class-1 exposure. Each is adopted
  only if > 0.319; the better one of the two ships.
  **Results (2026-09-28, kernel `alherma7/casmi2026-fpnet-submission` v13 / v15): with-lib = 0.247,
  no-lib = 0.297**, both below the shipped formula (0.317) -> **neither adopted**, kernel back to `RANKER = None`.
  Prediction for with-lib (0.29-0.37) **refuted**. Pair reading: no-lib > with-lib by +0.050 -> the Class-1
  below-gate cost is large on the test. No-lib still loses −0.020 although local said +0.013 (CV) / +0.072
  (report A): the harness measures Class 2 only; the no-lib probe already showed the model credits a truth's
  library score far less than the formula (RR +0.020 vs +0.067 from lib 0 to 0.79), consistent with learning
  "library hit = wrong" from Class-2-only training, reconstructed from `formula_score` minus the other
  features. Drift: LB delta / local report-A delta = −0.070 / +0.114 (with-lib), −0.020 / +0.072 (no-lib).
  **Follow-ups, none submitted (notebook 06 sections 8-11; rule: send only if report A in the Class-1
  condition "A1" has a CI not entirely < 0 AND report A in the Class-2 condition "A2" has mean > 0):**
  Class-1 + Class-2 mixed training A1 −0.103; monotone constraints on `lib`/`formula_score` A1 −0.053
  (`mono_c2`, same A2 as no-lib, whose LB was −0.020 -> A1 anticipates the LB direction) and −0.029
  (`mono_mixed`); formula order with library-hit candidates pinned in place A1 +0.001 but A2 gain gone
  (−0.003..−0.007) -> **all of the ranker's Class-2 gain comes from demoting wrong candidates with a library
  hit**; second threshold (ranker only when the molecule's max library score < tau2; tuning-only OOF,
  `scripts/ranker_second_threshold.py`): Class 1 already loses at tau2 = 0.1 (−0.006 with 3% of its groups
  routed, C2 +0.004) -> no useful tau2. Public-notebook-style changes (`scripts/ranker_public_style_cv.py`,
  tuning OOF, control reproduces section 8 exactly: C2 +0.0277 / C1 −0.0170): gated rows in training C1
  −0.016, + group-relative library features and library x FPNet agreement −0.013, + Class-1 weight 50% −0.009
  (C2 drops to +0.023); every C1 CI entirely < 0 -> not the fix. Untested: a Class-1 table whose FPNet
  logits are in-sample (as for real Class-1 test molecules); the LB losses already included that effect. **Sub-project C CLOSED as a negative result (2026-09-28);** kernel
  stays `RANKER = None` (0.317); `src/ranker*.py` kept, tested, for a future stronger Class-2 signal.
- **MIST view (2026-09-29, plan `2026-09-28-mist-view.md`, notebook 07) — pre-registered before upload.**
  One change vs the shipped R1+R2 v=4 (0.317): the FPNet term becomes `v * mean(z_FPNet, z_MIST)`, MIST =
  FRIGID's pretrained MassSpecGym encoder (`mist_msg.pt`; host: MIST encoders released with FRIGID are
  eligible, thread 2026-09-27). Equivalence check (Task 3) PASS after `MAX_PEAKS` 50 -> 60. Notebook 07 on
  report A: MIST alone vs mass alone +0.415 CI [+0.361, +0.469]; send rule met: A2 +0.118 CI [+0.089, +0.148],
  A1 +0.040 CI [+0.022, +0.059]. **Contaminated:** 214/250 report-A molecules are in MassSpecGym's training
  fold, and 99.2% of MassSpecGym molecules are in our train, so the test's Class-2 molecules are almost never
  seen by MIST. On the 36 unseen molecules MIST alone = FPNet alone (0.429 vs 0.428) and the combination gives
  A2 +0.027 CI [−0.012, +0.069], A1 +0.011 CI [−0.015, +0.038]. Coverage 84% of report A (molecule, draw),
  93% of visible test molecules; MIST adds ~2.5 min to the kernel. **Prediction (wide): LB in [0.305, 0.335],
  central 0.320; adopt only if > 0.319.**
  **Result (2026-09-29): LB = 0.279** (ref 56665867, kernel v17): −0.038 vs 0.317, below the pre-registered
  range -> **not adopted**, kernel back to `MIST = False` (shipped stays R1+R2 v=4, 0.317). Drift: LB delta /
  local report-A delta = −0.038 / +0.118 (all 250; A1 +0.040), −0.038 / +0.027 on the 36 molecules MIST never
  saw. Both A1 and A2 pointed the wrong way, the first time A1 misses the LB direction: the MIST contamination
  is not the whole story (even the "unseen" subset said +). Not diagnosed further (no extra LB probe spent).
- **Ranker with test-like Class-1 weights `c1w` (2026-09-29, branch `ranker-c1-reweight`) — pre-registered.**
  Trigger: public notebooks built on Ahmed Berat Özer's pipeline reach 0.353-0.366 (his engine + 90-feature
  LightGBM ranker alone, `casmi26-v2-baseline`, 0.354); his ranker orders all candidates and trains on
  simulated Class 1/2/3 groups. Diagnosis of ours: the Class-1 training truths (one library queried, the
  others kept) are near-duplicate uploads, 67% with lib >= 0.95; timsTOF queries against other instruments
  (the test's case; `scripts/class1_timstof_target.py`, 2,288 enveda-180 structures, 5 draws, no FPNet, report
  A unused) give **0% >= 0.95, median 0.79, 50.5% in 0.3-0.8, only 46% above the 0.8 gate** (report A1:
  1.8%, 0.84). A mixed ranker therefore learns "mid library score = wrong". `scripts/train_ranker_c1w.py`:
  notebook 06 section 8 recipe (121 rounds) with Class-1 groups reweighted per truth-lib bin to that target
  (Kish-effective 782 of 6,665 groups). Control reproduces section 8 (A1 −0.1025); c1w vs formula: **A1 +0.022
  CI [+0.003, +0.042], A2 +0.065 CI [+0.046, +0.085]** -> send rule met; adopt if LB > 0.322.
  **Result: LB = 0.313** (kernel v18): inside the noise band of 0.317 -> **not adopted**, kernel back to
  `RANKER = None`. Reading: the reweighting removed the Class-1 damage (rankers with lib 0.247 -> 0.313) but
  the ranker's Class-2 gain on report A (+0.065) does not reach the LB, as with the no-lib ranker (A2 gain,
  LB 0.297). Class-2 ordering on report A over-predicts the LB for our 16-feature ranker.
- **Parameter probes on the shipped R1+R2 v=4 (2026-09-30) — pre-registered before upload.** One change
  each, same kernel and datasets (`kaggle/fpnet_submission`, knobs `GATE_PROBE`, `V_PROBE`, `FP_MAX_LIB`);
  adopt only if LB > 0.322 (0.317 + the ~0.005 noise band), else the knob goes back to `None`.
  **G1** `gate_tau` 0.8 -> 0.7: only 46% of test-like Class-1 truths reach 0.8 (timsTOF target above), so
  lowering the gate lifts truths in [0.7, 0.8) above every ungated candidate; it also lifts wrong Class-2
  library hits in that band. Central guess 0.317-0.325; below 0.312 => wrong Class-2 hits dominate the band.
  **V8** v 4 -> 8: public s2 was flat 2-8 (0.298 / 0.303 / 0.299) but R1+R2 gained +0.014 from v=2 to 4;
  central guess 0.315-0.320. **P4** `fp_max_lib = 0.5` (pre-registered 2026-09-26, never sent): FPNet term
  off when the molecule's best library score >= 0.5; > 0.317 if FPNet hurts library-backed molecules,
  within the band otherwise.
  **Dropped, none sent (user decision, same day):** all three tune the fixed formula and its gate, which the
  chosen next step (a trained ranker over all candidates, no gate, after Özer's public pipeline) replaces;
  expected effects are near the noise band. G1 stays a reasonable probe if we fall back to the formula.
- **Isomer bench and why report A over-predicts learned models (2026-09-30, plan
  `2026-09-30-isomer-bench.md`, notebook 08, branch `isomer-bench`).** Trigger: forum (5th place) — public LB
  ~133 molecules, gains < ~0.03 invisible; validate on same-formula isomer panels from several sources.
  Built `src/bench.py` (panels cut from the ranker tables, per-source panels, test-like Class-1 weights, LB
  paired SE) and `scripts/backtest_bench.py` (13 LB-known pairs). **LB noise:** single-draw paired SE 0.011-0.029
  (median ~0.014); only **5 clear pairs** (|LB delta| > 2 SE): public s2 v0 -> 0.5 / 1 / 2 / 4 (+0.031..+0.058)
  and ranker with-lib (-0.070). Decisions made on ~0.014 LB deltas (R1+R2 vs R1, v=4 vs 2) were never
  significant. **Panels add nothing** (report A: 68 of 86.5 candidates share the truth's formula, a panel is
  almost the full list). **Pre-registered rule fails** (A1 vetoes every FPNet-weight step the LB rewarded); the
  09-28 A1-CI filter would also miss v0->2, v0->4 and MIST. Report A mixed 83/17 gets the direction of all
  4 FPNet-weight steps right but **over-predicts every learned model**: rankers +0.055..+0.066 vs LB
  -0.004..-0.070, MIST +0.105 vs -0.038. Three pre-registered explanations refuted: (1) familiarity (low vs
  high truth-analog Tanimoto halves over-predict alike); (2) spectra per molecule (all np-examples spectra,
  4.74/molecule: gains unchanged, `--all-spectra`); (3) train/serve skew (`scripts/diag_submission_path.py`
  runs the submission code on report A with the new `held_out` diagnostic condition: ranker gains reproduce,
  +0.089/+0.057/+0.057 vs local +0.098/+0.068/+0.063; the formula's +0.026 comes from the metric's tautomer
  matching, which the local tables' plain-inchikey14 labels miss). **Conclusion:** report A can judge FPNet-weight
  changes, not learned rankers; what differs is the hidden test molecules themselves. Rankers are not dropped
  (public rankers reach 0.339-0.354): the next step studies what Özer's ranker does differently, with the LB as
  judge and a threshold the noise cannot fake (>= ~0.34).
- **Why our rankers fail, Opus study (2026-09-30, `.superpowers/sdd/2026-09-30-isomer-bench/ozer_ranker_study.md`,
  numbers re-checked).** All of our rankers' local gain sits in groups whose formula top-1 (ungated) has a library
  hit: report A +0.278 there vs +0.005 elsewhere (report_b +0.197 vs +0.012). In the Class-2 training tables no
  truth has lib > 0 while 27.5% of wrong ungated candidates do, so the model learns "library hit below the gate =
  wrong" (H1); report A has the most such groups (41% vs 29-31%), hence the over-prediction. Our 16 features carry
  no isomer evidence of their own (H2). Next: evidence features (subformula, parsimony fragmentation, FPNet views)
  with a ranker that only reorders no-library-hit candidates; later drop the gate with test-like Class-1 groups.
  **G1 re-activated as a test of H1, pre-registered before upload** (one change vs shipped R1+R2 v=4, 0.317:
  `gate_tau` 0.8 -> 0.7; only molecules with a best library score in [0.7, 0.8) can move, so the paired SE is
  well below the 0.014 median). H1 predicts that library hits below the gate are right more often on the test than
  in our Class-2 simulation: **LB >= 0.317** supports H1 (then the gate is too strict and a regime-mixed ranker
  should learn when a mid-range hit is right); **LB <= 0.310** means mid-range hits are mostly wrong on the test
  and weakens H1. Not adopted as shipped config unless > 0.322.
  **Result: G1 = 0.316** (kernel v19): between the two pre-registered bounds, equal to 0.317 within noise ->
  gate 0.7 changes nothing measurable; H1 neither supported nor weakened by this probe; not adopted, kernel back
  to `GATE_PROBE = None` (gate 0.8).
- **Evidence ranker, step 1 — signal test (2026-09-30, branch `ranker-evidence`, spec/plan
  `2026-09-30-evidence-ranker`).** Own MetFrag-lite with parsimony (`src/fragments.py`, numba, 0.48 ms/structure),
  FPNet single/merged views and cosine, analog ranks (`src/evidence.py`); library-hit candidates pinned at their
  formula slots so the model cannot learn the library rule (`ranker.order_candidates_pinned`); seed bag; all wired
  through the submission path. Baseline (old 16 features, pinned): OOF −0.006. **Pre-registered cheap test** (Class-2
  tables with 2 draws, 1,860 molecules, 5-fold OOF, 5 seeds): overall **+0.012 [+0.006, +0.018]**; fragmentation
  carries it (without `frag_*` +0.001); but only **2 of 5 sources** have CI > 0 (gnps, pluskal_ms2; massbank, riken,
  mona+msdial positive but CI crosses 0); report A class 2 +0.006 [−0.005, +0.017]; the model loses −0.010 on
  groups the formula already ranked first. **Rule (≥ 3 of 5 sources) fails → evidence ranker stopped**, no full
  build, no submission. Even if it had passed, +0.012 locally is far below what the LB can resolve (~0.03) or the
  0.340 threshold. Kept in `src/` (tested) as a building block. Next: FPNet improvement (the lever that produced every
  LB gain so far and whose changes report A predicts correctly).

## Validation policy (2026-09-26, plan `2026-09-26-harness-diagnosis-and-fpnet-retrain.md` Task 2.1)

Evidence behind it (notebook 05 tables `data/processed/diagnosis/`, LB probes P0-P3): on report A
(np-examples, never trained on by ours or the public weights) the harness **orders** the two
FPNet weights like the LB (public - ours = +0.051, CI [+0.035, +0.069]; LB +0.015), but it
**sizes** neither (ours +0.006 local vs +0.024 LB; public +0.057 vs +0.039) and it put the
optimum of `v` at ~1-2 where the LB prefers >= 2 (v=0.5 / 1 / 2 = 0.276 / 0.284 / 0.298). Our
pipeline is deterministic on the LB (identical resubmission = identical score).

1. **Local harness = filter.** It decides leaks (zero self-matches), candidate recall per class,
   crashes/NaN, gross sign errors and compatibility (bits, shapes). It does not predict LB size
   and does not choose `v` or any threshold.
2. **Local model ranking = pre-filter only**, and only on a cohort that neither model trained on
   (report A for the public weights; report A, B or tuning for models trained on our frozen
   split). A model that loses locally on such a cohort by a CI entirely below 0 is not submitted.
3. **LB = selector** for anything touching FPNet, `v` or the combination: one change per
   submission against a named reference, prediction written here first, result recorded
   whatever it is. Resolution = 0.002 (P1 reproduced 0.284 exactly).
4. **Record the drift:** after each LB-scored change, write LB delta / local delta (report A).
5. **Final selection (2 submissions):** the best public-LB configuration, and the best one that
   differs from it in a single axis, to hedge public/private split noise.

## Row-wise noise floor (spec Section 4.6)

**sd = 0.0118 MRR@25**, measured 2026-09-22 by resampling the 1,146 corrected tier1_sim
molecules of the Channel 1 gate cohort (entropy arm, 2,000 resamples); 95% spread
[0.6771, 0.7236] around a mean of 0.6995. Any single-arm MRR@25 difference smaller than
roughly this is not distinguishable from resampling noise at this cohort size without
either a bigger cohort or a paired comparison — the Channel 1 gate's own +0.0218 effect is
comfortably above it, which is why that verdict stands.

This also **validates the plan amendment's power assumption** (point 5, "the standard error
of an MRR is about 0.40/sqrt(n) — assumption; replace with the measured value"): at
n = 1,146 that formula predicts 0.0118, and the measured value is 0.0118. Treat it as
measured from here on.

Re-measure whenever the fold structure, candidate pool, or model class changes. Note this
is the *cohort-size* noise floor and is separate from the ~0.006 leaderboard
resubmission noise recorded in the Channel 1 plan's Global Constraints.

## Next steps

Housekeeping items 1-6 from earlier sessions are done: the research pass, the 7
installed skills and a pruned `skills-lock.json` are committed; the header path is fixed;
the COCONUT / instrument / tier-sim findings are re-derived in `notebooks/01_eda.ipynb`
(sections 6, 10, 11); item 5's candidate-pool decision was superseded by the Channel 1
plan amendment; and `RESOURCES.md` now carries the COCONUT and PubChem data entries.

**The main build**

- [x] **7. Execute `docs/superpowers/plans/2026-09-18-casmi-channel1-tiersim.md`**
  (9 tasks, 9 done, 2026-09-22). Amended on 2026-09-21 (see the amendment at the top of
  the plan): two levels (tier 1 vs none), independent-measurement queries
  (`enveda-np-examples`, CASMI 2017 use B), a metric-free near-duplicate rule,
  similarity-cluster splits beyond Channel 1, and no forced-tier-3 sweep. Results in the
  Progress log above.
- [x] **8. Record the row-wise noise floor in this README** (spec Section 4.6) — done, see
  the "Row-wise noise floor" section above.

**After the Channel 1 gate**

- [x] **9. Channel 1 uses entropy weighting.** The gate settled spec Section 5's open
  question on our own harness (+0.0218 MRR@25, 95% CI [0.0128, 0.0307]). Note the effect
  is real but *small* next to the metric's own level (0.70 vs 0.68), so do not spend
  further effort tuning the similarity metric — the headroom is elsewhere.
- [ ] **10. Treat any cross-library "Class 1" number as inflated until deduplicated.**
  52.8% of this cohort's tier1_sim molecules were the same measurement re-uploaded by a
  second library. Any later channel that is evaluated on multi-library structures needs
  the same `src/dedup.py` correction, or its recall is measuring re-upload rates.
- [x] **11. Next channel: database retrieval (Class 2).** Done as Channel 2
  (`src/channel2.py`, notebook `03_channel2_analogs.ipynb`; public LB 0.151 -> 0.245).
  Original motivation: Channel 1 scores ~0.03 on every
  molecule without a surviving reference, which is 61.8% of even this deliberately
  Class-1-rich cohort — that gap is the whole remaining problem, and a library match
  cannot close it by construction. The candidate pool (PubChem/COCONUT) and the class-mix
  reweighting that the amendment moved out of Channel 1 belong to that plan.
- [x] **12. First real Kaggle submission (2026-09-23): Channel 1 only.** Entropy library
  match against all of train plus nearest-mass padding to 25 guesses (`src/submission.py`,
  notebook `alherma7/casmi2026-channel1-submission`, 2.4 min on the visible test).
  Public LB score: **0.151** -- exactly the ~0.15 the forum reports for library-match-only
  pipelines, so the packaging, offline run and submission format are validated end to end.
