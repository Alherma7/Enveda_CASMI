# FPNet + ISDB Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** retrain R2 (seed 1) with ISDB's 138k CFM-ID natural-product spectra added to train, as a one-difference
comparison against R2 seed 1 without ISDB.

**Architecture:** `src/isdb.py` parses the MGF into train-like rows; `spectra_store.build_store` appends several
parquet files; `fpnet_train --extra-keys` adds the ISDB structures to the training keys (leak-asserted);
`scripts/build_isdb.py` writes the parquet + key list; a Kaggle dataset + training-kernel variant runs it.

**Tech Stack:** numpy, pandas, pyarrow, torch (existing FPNet), pytest. Python `C:\Users\alher\anaconda3\envs\casmi2026\python.exe`.

**Spec:** `docs/superpowers/specs/2026-09-30-fpnet-isdb-design.md`.

## Global Constraints

- ISDB rows: `ingest_lib = "isdb"`, `instrument_type = "in-silico CFM-ID 4"`, `ionization_mode = "positive"`,
  `adduct = "[M+H]+"`, `collision_energy_ev = None`; `inchikey14` = first 14 characters of INCHIKEY.
- Excluded structures = union of cohorts `tuning`, `report_a`, `report_b`, `internal_val` (never trained on).
- Train rows keep their store indices (ISDB appended after train).
- Validation set and every other training flag identical to the R2 seed-1 control.

## Review Focus

- MGF records with no peaks, a missing INCHIKEY or a malformed peak line: skipped and counted, never a crash.
- An ISDB key that is also a train key: allowed (extra spectrum for a known structure), no duplicate target issue.
- An ISDB key missing from the pool (140 of 149,176): dropped by `training_rows` (no target) — reported by the build script.

---

### Task 1: `src/isdb.py` — MGF parser
- [ ] Test (`tests/test_isdb.py`): a two-record MGF text (one normal, one with no peaks) plus a record without
  INCHIKEY → `parse_mgf(path)` returns one row with the STORE_COLUMNS values above, peaks as float arrays in file
  order, `skipped == 2`.
- [ ] Implement `parse_mgf(path) -> tuple[pd.DataFrame, int]` (streaming line parser; intensities divided by their max).
- [ ] Commit.

### Task 2: `build_store` over several parquet files
- [ ] Test (`tests/test_spectra_store.py`): two parquet files (3 + 2 rows) → 5 rows, `rows.parquet` keys in order
  (first file first), same encodings as building each file alone.
- [ ] Implement: `build_store(paths, out_dir, log)` accepting a Path or a list of Paths (total rows = sum).
- [ ] Commit.

### Task 3: `fpnet_train --extra-keys`
- [ ] Test: end-to-end fixture of `test_main_trains_end_to_end_from_explicit_paths` plus a JSON with an extra key
  that has store rows → more training spectra than without; an extra key that is an evaluation key → AssertionError.
- [ ] Implement: `--extra-keys` (JSON list); training keys = train ∪ extra; `assert_no_leak` on the union.
- [ ] Commit.

### Task 4: `scripts/build_isdb.py` + Kaggle staging
- [ ] Script: parse `data/external/isdb/isdb_lotus_pos_energySum.mgf`, drop excluded structures, write
  `data/processed/isdb/isdb_pos.parquet` and `isdb_keys.json`; print counts (parsed, skipped, excluded, not in
  pool, new vs train). Run it locally (light).
- [ ] `kaggle/isdb_dataset/dataset-metadata.json` (private `alherma7/casmi2026-isdb`, licence CC-BY-4.0, source note).
- [ ] Training kernel `kaggle/fpnet_train_m_ctr_aug_isdb/` (copy of `fpnet_train_m_ctr_aug`, SEED = 1, RUN
  `m_ctr_aug_isdb_seed1`, store built from train.parquet + isdb_pos.parquet, `--extra-keys isdb_keys.json`,
  dataset source `alherma7/casmi2026-isdb`).
- [ ] Full suite green; commit; give the user the upload/push commands (after the R2 seed-1 control run).

### Task 5 (after both runs): evaluation and LB
- [x] Download both outputs; `scripts/filter_fpnet_on_report_a.py` for R1 + R2-ISDB vs R1 + R2 seed 1 at v = 4
  (mixed 83/17 A2/A1, molecule CI) and the internal-val curves. (Done with `scripts/compare_fpnet_report_a.py`.)
- [x] README pre-registration; if the mixed delta > 0: submission kernel `RUNS` entry, weights dataset version,
  commands for the user. Adopt rule: LB ≥ 0.317 and local mixed CI > 0.
  **Outcome (2026-10-01):** pre-registered in `docs/decision-log.md` (commit 7dcabb9); mixed +0.0004
  [−0.0078, +0.0079] → CI includes 0 → no submission, ISDB-in-training discarded. Plan closed.
