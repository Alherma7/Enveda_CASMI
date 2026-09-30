# FPNet + ISDB synthetic spectra — design

Date 2026-09-30. Branch `fpnet-seeds` (the seed bag work is the control). Decision trail: README "Isomer bench…",
"Evidence ranker, step 1 — signal test"; the user chose FPNet improvement after the evidence ranker stopped.

## 1. Why

Every LB gain so far came from FPNet (0.245 → 0.317), and report A predicts the direction of FPNet changes (4 of 4
clear LB pairs), unlike learned rankers. FPNet only knows train's chemistry: ~275k structures, 66% drug-like
enveda-180. The hidden test is timsTOF natural products. Forum hint (hengck23): train with a forward model's
spectra ("1 TB of training data").

## 2. Data: ISDB v5 (no simulation needed)

ISDB v5 (Zenodo 14887271, CC BY 4.0; CFM-ID 4.4.7; host approved CFM-ID 4 and, by the same logic, ISDB — rules
memory 2026-09-28): `isdb_lotus_pos_energySum.mgf`, **149,176** [M+H]+ spectra, one per structure, the sum of
CFM-ID's three energies, median 145 peaks. **138,272 structures are not in train**; 149,036 are in our pool (their
FPNet target fingerprints already exist in `fp_fpnet.npy`); **1,157 are in held-out cohorts** (tuning, report_b,
report_a — 169 of its 250 — internal_val) and are excluded. Negative mode (`isdb_lotus_neg_energySum.mgf`) and the
per-energy Wikidata files (~1 M structures) are a later step, only if this one helps.

## 3. Design

1. **Parse** (`src/isdb.py`, unit-tested): MGF → train-like parquet (`STORE_COLUMNS`): `inchikey14` (first 14 of
   INCHIKEY), `ingest_lib = "isdb"`, `precursor_mz`, `adduct = "[M+H]+"`, `ionization_mode = "positive"`,
   `instrument_type = "in-silico CFM-ID 4"` (instrument family "other", never timsTOF), `collision_energy_ev = None`
   (default CE, as the merged view), peaks and relative intensities. Held-out structures dropped at this step and
   asserted again at training time.
2. **Store**: `spectra_store.build_store` accepts several parquet files and appends them (train first, so train row
   indices do not move).
3. **Training** (`fpnet_train --extra-keys <json>`): training keys = `cohorts["train"]` ∪ the ISDB keys; the leak
   assertion covers the union; validation (NP-only internal val, hard-negative top-1) unchanged, so checkpoints stay
   comparable. Uniform sampling over rows: ISDB is ~6% of training spectra (no up-weighting in this first run).
4. **Run**: R2 recipe (merged view, merge_p 0.6 — a summed spectrum is closest to the merged view), **seed 1**,
   same 3 epochs / session budget. Control = R2 seed 1 without ISDB (the seed-bag run already planned): same seed,
   same validation, one difference.
5. **Local filter** (report A predicts FPNet changes): `scripts/filter_fpnet_on_report_a.py`, R1 + R2-ISDB vs R1 + R2
   seed 1, v = 4, mixed 83 % A2 + 17 % A1 per molecule; plus the internal-val hard-negative top-1 curve. Send to the LB
   only if the mixed delta is > 0.
6. **LB** (pre-registered in README before upload): R1 + R2-ISDB at v = 4 vs shipped 0.317. Adopt only if LB ≥ 0.317
   **and** the local mixed delta's CI is > 0 (the LB alone cannot resolve an FPNet change below ~0.02; report A's
   direction has matched every clear FPNet pair).

## 4. Cost

Parsing + store: minutes (local). One GPU run ~3.5 h (of 30 h/week); control run already budgeted (seed bag).
Kaggle: private dataset `casmi2026-isdb` (the parquet, ~0.2-0.4 GB), the training kernel variant, re-versioned src.

## 5. Risks

- CFM-ID spectra look unlike timsTOF (MIST lesson): mitigated by mixing (6%) and by the instrument flag; if it hurts,
  the internal-val curve and report A show it before the LB.
- Summed energies ≠ test's 20/40/60 eV single spectra: the single view (R1) is not retrained with ISDB in this step.
- ISDB contains test structures (it is a natural-product catalogue): legitimate (no test labels; like the pool).
