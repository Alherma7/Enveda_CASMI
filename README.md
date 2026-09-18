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

- [ ] Complete Section 2b research tracks (business context, CASMI 2012-2026 history,
  2023-2026 state of the art) before starting Channel 1.
- [ ] Write the Channel 1 (library match) implementation plan.
- [ ] Write the tier-simulation harness implementation plan (spec Section 4.2), gated on
  Task 8's feasibility check above.
