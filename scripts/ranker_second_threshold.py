"""Notebook 06 section 11 -- second threshold, tuning-only OOF: the Class-2 ranker (with lib) scores held-out
molecules in both conditions; route ranker if the group's max_lib < tau2, formula otherwise. Report A untouched."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import channel2, config, ranker, ranker_eval, ranker_features  # noqa: E402

TAU = channel2.SHIPPED_PARAMS.gate_tau
COLS = [*ranker_features.FEATURES, "label", "group", "molecule", "draw", "gated", "mass_error_da"]
D2, D1 = config.DATA_PROCESSED_DIR / "ranker", config.DATA_PROCESSED_DIR / "ranker_c1"

groups = pd.read_parquet(D2 / "groups.parquet")
clean_groups = groups[groups["cohort"].isin(["tuning", "report_b"])]
clean = pd.concat([pd.read_parquet(D2 / f"{c}.parquet", columns=COLS) for c in ("tuning", "report_b")],
                  ignore_index=True)
offset = int(groups["group"].max()) + 1
groups1 = pd.read_parquet(D1 / "groups.parquet").assign(group=lambda d: d["group"] + offset)
g1 = groups1[groups1["cohort"] == "tuning"]
t1 = pd.read_parquet(D1 / "tuning.parquet", columns=COLS).assign(group=lambda d: d["group"] + offset)

folds = ranker_eval.assign_folds(clean_groups["molecule"])
g1 = g1[g1["molecule"].isin(set(folds))]
t1 = t1[t1["molecule"].isin(set(folds))]
print(f"C2 groups {len(clean_groups)} ({clean_groups.molecule.nunique()} mol) | "
      f"C1 tuning groups in folds {len(g1)} ({g1.molecule.nunique()} mol)")

n = max(folds.values()) + 1
fold2, fold1 = clean["molecule"].map(folds), t1["molecule"].map(folds)
trainable = ~clean["gated"].to_numpy(bool)
rr2, rr1 = [], []
for k in range(n):
    v = (k + 1) % n
    tr = (~fold2.isin([k, v])).to_numpy() & trainable
    va = (fold2 == v).to_numpy() & trainable
    model = ranker.train(clean[tr], valid=clean[va])
    te2, te1 = clean[(fold2 == k).to_numpy()], t1[(fold1 == k).to_numpy()]
    rr2.append(ranker_eval.group_rr(te2, ranker.predict(model, te2), TAU))
    rr1.append(ranker_eval.group_rr(te1, ranker.predict(model, te1), TAU))
    print(f"fold {k}: {model.best_iteration} it")
rr2, rr1 = pd.concat(rr2), pd.concat(rr1)

maxlib2 = clean.groupby("group")["lib"].max()
maxlib1 = t1.groupby("group")["lib"].max()
f2 = clean_groups.set_index("group")["formula_rr"]
f1 = g1.set_index("group")["formula_rr"]

rows = []
for tau2 in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.01]:
    r2 = pd.Series(np.where(maxlib2.reindex(rr2.index) < tau2, rr2, f2.reindex(rr2.index)), index=rr2.index)
    r1 = pd.Series(np.where(maxlib1.reindex(rr1.index) < tau2, rr1, f1.reindex(rr1.index)), index=rr1.index)
    d2 = ranker_eval.paired_delta(ranker_eval.molecule_rr(clean_groups, r2), ranker_eval.molecule_rr(clean_groups, f2))
    d1 = ranker_eval.paired_delta(ranker_eval.molecule_rr(g1, r1), ranker_eval.molecule_rr(g1, f1))
    rows.append({"tau2": tau2, "C2_routed": np.mean(maxlib2 < tau2), "C2_delta": d2["mean"],
                 "C2_ci": f"[{d2['ci_low']:+.4f},{d2['ci_high']:+.4f}]",
                 "C1_routed": np.mean(maxlib1 < tau2), "C1_delta": d1["mean"],
                 "C1_ci": f"[{d1['ci_low']:+.4f},{d1['ci_high']:+.4f}]"})
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).round(4).to_string(index=False))
