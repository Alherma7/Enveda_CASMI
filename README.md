# CASMI 2026 — Molecule ID from Mass Spectra

Kaggle competition project: predict up to 25 ranked candidate 2D structures (SMILES) per
test molecule from its LC-MS/MS spectra, scored by MRR@25. See
`docs/superpowers/specs/2026-09-17-casmi-molecule-id-design.md` for the full design and
`RESOURCES.md` for sourcing. Implementation plan and task briefs live in
`.superpowers/sdd/2026-09-17-casmi-foundation/`.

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

Ordered by what blocks what, not by importance. Items 1-3 are minutes of work and clear
the way; items 4-6 are the real next chunk; item 7 is the main build.

**Quick — unblocks everything else**

- [ ] **1. Commit the working tree.** Three logical commits are sitting uncommitted (see
  `git status`): (a) `RESOURCES.md` + the spec's Section 2b edits — the completed Track
  A/B/C research pass; (b) `.agents/`, `.claude/skills/`, `skills-lock.json` — the 7
  installed scientific skills; (c) `notebooks/01_eda.ipynb` — a one-line kernel
  `display_name` change only, no analysis change; fold it into (a) or drop it.
- [ ] **2. Prune `skills-lock.json` before committing it.** It still lists all **166**
  skills from the accidental bulk install, while `.agents/skills/` correctly holds only
  the intended 7 (`database-lookup`, `deepchem`, `matchms`, `molfeat`, `paper-lookup`,
  `paperclip`, `torch-geometric`; `.claude/skills/` are junctions to them). Committing
  the 166-entry lock would re-install all of them on the next sync.
- [ ] **3. Fix the stale path in this README's header** — it points at
  `.superpowers/sdd/2026-09-17-casmi-foundation/`, which does not exist. Plans live in
  `docs/superpowers/plans/`.

**The real next chunk — finish spec Section 2c's EDA extension**

- [x] Section 2b research tracks (Track A problem framing, Track B CASMI 2012-2022
  history, Track C 2023-2026 deep-learning frontier) — written up in `RESOURCES.md`,
  **uncommitted** (see item 1).
- [ ] **4. Add the three missing EDA extension sections to `notebooks/01_eda.ipynb`**
  (Findings 6-8), each in the skill's question -> chart -> "finding + what this means"
  form. The numbers below were measured on the real `train.parquet` (2,539,608 rows) and
  `data/raw/coconut/coconut_csv_lite-09-2026.csv` (738,827 rows, 479,721 unique
  `inchikey14`) but are **not yet in the notebook** — re-derive them there rather than
  pasting them:
  - *Chemical-space overlap (train vs COCONUT):* only **26,140 / 275,810 (9.5%)** of
    train structures are in COCONUT. The per-library split is extreme: `enveda-np-examples`
    99.6%, `mona` 81.0%, `msdial` 80.3%, `riken` 79.0%, `massbank` 63.2%, `gnps` 37.0%,
    `pluskal_ms2` 17.4%, and **`enveda-180` 0.03%** — and `enveda-180` alone is 182,941 of
    the 275,810 unique structures (66%) and 1,153,785 of the rows (45%).
  - *Per-library instrument/collision-energy profile:* 82 distinct `instrument_type`
    strings, dominated by `timsTOF` (1.15M rows) and `Orbitrap` (746k), with unnormalized
    case variants (`QTOF`/`qTof`/`qtof`). `collision_energy_ev` coverage is wildly uneven —
    100% for `enveda-180`/`pluskal_ms2`, **0% for `gnps` and `masaryk`**, 7.6% for
    `spectraverse`. Max values up to 466 eV suggest a unit/normalization issue worth a look.
  - *Real tier-sim audit (COCONUT as the actual candidate pool):* tier1_sim **10.2%** /
    tier2_sim **4.5%** / tier3_sim **85.3%** over all structures (10.5/4.0/85.5 on a
    3,000-structure sample). The tier1_sim figure exactly reproduces Finding 1's 10.2%
    cross-library number, which is the cross-check that says the harness plumbing is right.
- [x] **5. Candidate-pool decision (2026-09-19): COCONUT pool, natural-product-library
  cohort.** The 4.5% / 85.3% tier2/tier3 split over all of train is an artifact of
  `enveda-180` (drug-like, 0.03% COCONUT overlap), not evidence COCONUT is too small for
  the test set: COCONUT covers 99.6% of `enveda-np-examples` (249/250, re-verified) and
  63-99% of the natural-product libraries. The plan now evaluates only on `riken`, `gnps`,
  `massbank`, `mona`, `msdial` structures, keeps PubChem deferred, and reports MRR per
  tier reweighted under several assumed class mixes (the forum's ~16/45/39% is
  leaderboard-probed, not host data). Also confirmed from a forum thread: all 250
  `enveda-np-examples` structures exist in other libraries, so never validate by
  `ingest_lib`.
  **SUPERSEDED (2026-09-21):** the COCONUT-only pool and the 5-library cohort were replaced. With the competition's pool (PubChem or COCONUT) 93.9% of the train is in PubChem and tier 3 is only 5.9% (0.17% in a 4-library cohort); a library match cannot score tier 2/3 anyway. See the amendment at the top of the Channel 1 plan and `notebooks/01_eda.ipynb` sections 10-11.
- [ ] **6. Update `RESOURCES.md`'s `## Pretrained models & external data` entry for
  COCONUT.** It still reads "license to be confirmed before use" although the file is
  downloaded and in use. Fill in the full skill-mandated format (license + link,
  commercial use, publicly free, which function uses it, bundling path, disclosure).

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

- [ ] **9. Channel 1 uses entropy weighting.** The gate settled spec Section 5's open
  question on our own harness (+0.0218 MRR@25, 95% CI [0.0128, 0.0307]). Note the effect
  is real but *small* next to the metric's own level (0.70 vs 0.68), so do not spend
  further effort tuning the similarity metric — the headroom is elsewhere.
- [ ] **10. Treat any cross-library "Class 1" number as inflated until deduplicated.**
  52.8% of this cohort's tier1_sim molecules were the same measurement re-uploaded by a
  second library. Any later channel that is evaluated on multi-library structures needs
  the same `src/dedup.py` correction, or its recall is measuring re-upload rates.
- [ ] **11. Next channel: database retrieval (Class 2).** Channel 1 scores ~0.03 on every
  molecule without a surviving reference, which is 61.8% of even this deliberately
  Class-1-rich cohort — that gap is the whole remaining problem, and a library match
  cannot close it by construction. The candidate pool (PubChem/COCONUT) and the class-mix
  reweighting that the amendment moved out of Channel 1 belong to that plan.
