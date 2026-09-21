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

- [ ] **7. Execute `docs/superpowers/plans/2026-09-18-casmi-channel1-tiersim.md`**
  (9 tasks, 0 done). Amended on 2026-09-21 (see the amendment at the top of the plan): two levels (tier 1 vs none), independent-measurement queries (`enveda-np-examples`, CASMI 2017 use B), a metric-free near-duplicate rule, similarity-cluster splits beyond Channel 1, and no forced-tier-3 sweep. Tasks 1-4 (peak cleaning, entropy
  similarity, cosine baseline) can start immediately.
- [ ] **8. Record the row-wise noise floor in this README** once Task 9 Step 4 produces it
  (spec Section 4.6) — re-measure whenever the fold structure, candidate pool, or model
  class changes.
