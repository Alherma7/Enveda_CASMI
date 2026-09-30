"""Train/serve skew check (isomer-bench follow-up, 2026-09-30): run the SUBMISSION code path
(`submission.build_channel2_submission`, exactly what the Kaggle kernel runs) on the 250 report-A
molecules as a fake test (every enveda-np-examples spectrum, molecule_id = inchikey14), under the
same Class-2 condition as `build_ranker_dataset.py` (the 3,343 held-out molecules leave train and
their train-only pool rows are excluded), with the formula and with each trained ranker. Scores
every run with the competition metric and compares with the local tables
(`data/processed/ranker_allspec/report_a.parquet`, built by the dataset builder's path).

Resumable: each run's CSV is written to data/processed/diag/ and skipped on a rerun.

    python scripts/diag_submission_path.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import (channel2, class2eval, config, data, evaluate, fpnet_data, ranker, ranker_data,  # noqa: E402
                 ranker_eval, submission)
from src import pool as pool_mod  # noqa: E402

OUT = ROOT / "data/processed/diag"
VIEWS = [(ROOT / "models/fpnet/s_ctr_aug/best.pt", "single"), (ROOT / "models/fpnet/m_ctr_aug/best.pt", "merged")]
RUNS = {"formula": None, "with-lib": "ranker_r1r2.txt", "no-lib": "ranker_r1r2_nolib.txt", "c1w": "ranker_r1r2_c1w.txt"}
TEST_COLS = ["ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct", "ionization_mode",
             "instrument_type", "precursor_mz", "collision_energy_orig", "collision_energy_ev",
             "collision_energy_orig_units", "inchikey14"]
t0 = time.time()
log = lambda msg: print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)  # noqa: E731
OUT.mkdir(parents=True, exist_ok=True)

# held-out set exactly as build_ranker_dataset.py (Class-2 condition)
cohorts = fpnet_data.load_cohorts()
meta = data.load_metadata(config.TRAIN_PARQUET)
present = set(meta["inchikey14"])
pool = pool_mod.load_pool()
held = set()
for name in ("tuning", "report_b", "report_a"):
    held |= {k for k in cohorts[name] if k in present}
held |= set(ranker_data.internal_val_np(meta, cohorts["internal_val"], pool))
assert len(held) == 3343, len(held)
report_a = sorted(k for k in cohorts["report_a"] if k in present)
answers = meta.loc[meta["inchikey14"].isin(set(report_a))].groupby("inchikey14")["normalized_smiles"].first().to_dict()
del pool

test_path = OUT / "test_report_a.parquet"
if not test_path.exists():
    rows = meta.index[(meta["ingest_lib"] == class2eval.REPORT_LIB) & meta["inchikey14"].isin(set(report_a))]
    test = data.load_rows_by_position(config.TRAIN_PARQUET, rows, columns=TEST_COLS)
    test = test.rename(columns={"inchikey14": "molecule_id"})
    test.insert(1, "spectrum_id", np.arange(len(test)))
    test.to_parquet(test_path, index=False)
    log(f"fake test: {len(test):,} spectra, {test['molecule_id'].nunique()} molecules")
del meta

for name, model_file in RUNS.items():
    out = OUT / f"sub_{name}.csv"
    if out.exists():
        log(f"{name}: already on disk, skipped")
        continue
    frame = submission.build_channel2_submission(
        config.TRAIN_PARQUET, test_path, pool_mod.POOL_DIR, log=log, params=channel2.SHIPPED_PARAMS,
        fpnet_fp_name=pool_mod.FPNET_FP_FILE, fpnet_views=VIEWS,
        ranker_path=None if model_file is None else ROOT / "models/ranker" / model_file, held_out=frozenset(held))
    frame.to_csv(out, index=False)
    log(f"{name}: written")

# score with the metric, per molecule
rr = {}
for name in RUNS:
    sub = pd.read_csv(OUT / f"sub_{name}.csv")
    preds = dict(zip(sub["molecule_id"], sub["smiles"].str.split(";")))
    rr[name] = pd.Series({m: evaluate.reciprocal_rank(preds.get(m, []), s) for m, s in answers.items()})
kernel = pd.DataFrame(rr)

# the local table (dataset-builder path), same molecules, same condition, all spectra
t = pd.read_parquet(ROOT / "data/processed/ranker_allspec/report_a.parquet")
mol = t.groupby("group")["molecule"].first()
local = {"formula": ranker_eval.group_rr(t, t["formula_score"].to_numpy(), 0.8)}
for name, model_file in RUNS.items():
    if model_file is not None:
        local[name] = ranker_eval.group_rr(t, ranker.predict(ranker.load(ROOT / "models/ranker" / model_file), t), 0.8)
local = pd.DataFrame({n: s.groupby(mol.reindex(s.index).to_numpy()).mean() for n, s in local.items()})
common = kernel.index.intersection(local.index)
rows = []
for name in RUNS:
    k, loc = kernel.loc[common, name], local.loc[common, name]
    row = {"run": name, "kernel_mrr": k.mean(), "local_mrr": loc.mean(), "same_rr_share": float((k - loc).abs().lt(1e-9).mean())}
    if name != "formula":
        row["kernel_delta"] = (k - kernel.loc[common, "formula"]).mean()
        row["local_delta"] = (loc - local.loc[common, "formula"]).mean()
    rows.append(row)
result = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(f"molecules: kernel {len(kernel)}, local {len(local)}, common {len(common)}; kernel MRR on all 250:")
print(kernel.mean().round(4).to_string())
print(result.round(4).to_string(index=False))
result.to_csv(OUT / "skew_check.csv", index=False)
kernel.join(local, lsuffix="_kernel", rsuffix="_local").to_csv(OUT / "per_molecule.csv")
