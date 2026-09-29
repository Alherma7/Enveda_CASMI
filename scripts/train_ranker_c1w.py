"""Mixed Class-1 + Class-2 ranker (notebook 06 section 8 recipe) with Class-1 groups reweighted so the
truth-library-score distribution matches a test-like target (2026-09-29).

Why: the Class-1 training groups (one library queried, the others kept) are mostly near-duplicate
uploads -- 67% of truths score lib >= 0.95 -- while timsTOF queries against other instruments (the
test's situation, `scripts/class1_timstof_target.py`) give 0% >= 0.95 and a median of 0.79. Trained on
the former, the mixed ranker learns "a mid library score means wrong" and sinks test-like Class-1
truths (A1 -0.103). Report A is not used to build the weights.
Pre-registered: the control must reproduce section 8's A1; the variant passes if A1 mean >= -0.005
and A2 CI low > 0 (both vs the shipped formula). Saves models/ranker/ranker_r1r2_c1w.txt + its
self-check sample.

    python scripts/class1_timstof_target.py && python scripts/train_ranker_c1w.py
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import channel2, config, ranker, ranker_eval, ranker_features  # noqa: E402

MODEL = ROOT / "models/ranker/ranker_r1r2_c1w.txt"
TAU = channel2.SHIPPED_PARAMS.gate_tau
FEATS = list(ranker_features.FEATURES)
COLS = [*FEATS, "label", "group", "molecule", "draw", "gated", "mass_error_da"]
EDGES = np.array([0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0001])

D2, D1 = config.DATA_PROCESSED_DIR / "ranker", config.DATA_PROCESSED_DIR / "ranker_c1"
groups = pd.read_parquet(D2 / "groups.parquet")
table = {c: pd.read_parquet(D2 / f"{c}.parquet", columns=COLS) for c in ("tuning", "report_b", "report_a", "internal_val_np")}
clean_groups = groups[groups["cohort"].isin(["tuning", "report_b"])]
folds = ranker_eval.assign_folds(clean_groups["molecule"])
extra_set = set(groups.loc[groups["cohort"] == "internal_val_np", "molecule"])  # USE_EXTRA = True (notebook 06)
base = pd.concat([table["tuning"], table["report_b"], table["internal_val_np"]], ignore_index=True)
offset = int(groups["group"].max()) + 1
groups1 = pd.read_parquet(D1 / "groups.parquet").assign(group=lambda d: d["group"] + offset)
table1 = {c: pd.read_parquet(D1 / f"{c}.parquet", columns=COLS).assign(group=lambda d: d["group"] + offset)
          for c in ("tuning", "report_a", "internal_val_np")}
mixed = pd.concat([base, table1["tuning"], table1["internal_val_np"]], ignore_index=True)
g1_clean = groups1[groups1["cohort"] == "tuning"]

# rounds exactly as section 8 (median of the mixed CV's early-stopping iterations)
rr_mixed, iters_mixed = ranker_eval.cross_validate(mixed, pd.concat([clean_groups, g1_clean]), folds,
                                                   extra_molecules=extra_set, gate_tau=TAU, by_group=True)
ROUNDS = int(np.median(iters_mixed))
print("rounds", ROUNDS, iters_mixed, flush=True)

# Class-1 group weights: target bin share / training bin share, renormalised to the natural Class-1 total
target = pd.read_parquet(D1 / "timstof_truth_lib.parquet")["truth_lib"].to_numpy()
p_target = np.histogram(target, EDGES)[0] / len(target)
train_c1 = groups1[groups1["cohort"].isin(["tuning", "internal_val_np"])]
p_train = np.histogram(train_c1["truth_lib"], EDGES)[0] / len(train_c1)
ratio = np.divide(p_target, p_train, out=np.zeros_like(p_target), where=p_train > 0)
bin_of = np.clip(np.digitize(train_c1["truth_lib"].to_numpy(), EDGES) - 1, 0, len(EDGES) - 2)
w_group = pd.Series(ratio[bin_of], index=train_c1["group"].to_numpy())
w_group *= len(w_group) / w_group.sum()
print(pd.DataFrame({"bin": [f"{a:.2f}-{b:.2f}" for a, b in zip(EDGES[:-1], EDGES[1:])], "train": p_train.round(3),
                    "target": p_target.round(3), "weight": ratio.round(2)}).to_string(index=False))
print(f"effective Class-1 groups (Kish) {w_group.sum() ** 2 / (w_group ** 2).sum():.0f} of {len(w_group)}", flush=True)


def fit(frame, weights):
    ds = lgb.Dataset(frame[FEATS].to_numpy(np.float32), label=frame["label"].to_numpy(),
                     group=ranker.group_sizes(frame["group"].to_numpy()), weight=weights,
                     feature_name=FEATS, free_raw_data=False)
    return lgb.train(ranker.PARAMS, ds, num_boost_round=ROUNDS)


ra, ra_groups = table["report_a"], groups[groups["cohort"] == "report_a"]
ra1, ra1_groups = table1["report_a"], groups1[groups1["cohort"] == "report_a"]
a2_formula = ranker_eval.molecule_rr(ra_groups, ra_groups.set_index("group")["formula_rr"])
a1_formula = ranker_eval.molecule_rr(ra1_groups, ra1_groups.set_index("group")["formula_rr"])
train_rows = mixed[~mixed["gated"]]
w_rows = train_rows["group"].map(w_group).fillna(1.0).to_numpy()  # Class-2 groups keep weight 1
rows, models = [], {}
for name, weights in (("control", None), ("reweighted", w_rows)):
    model = models[name] = fit(train_rows, weights)
    a2 = ranker_eval.molecule_rr(ra_groups, ranker_eval.group_rr(ra, model.predict(ra[FEATS].to_numpy(np.float32)), TAU))
    a1 = ranker_eval.molecule_rr(ra1_groups, ranker_eval.group_rr(ra1, model.predict(ra1[FEATS].to_numpy(np.float32)), TAU))
    d2, d1 = ranker_eval.paired_delta(a2, a2_formula), ranker_eval.paired_delta(a1, a1_formula)
    rows.append({"variant": name, "A2": round(a2.mean(), 4), "A2-formula": round(d2["mean"], 4),
                 "A2_ci": (round(d2["ci_low"], 4), round(d2["ci_high"], 4)), "A1": round(a1.mean(), 4),
                 "A1-formula": round(d1["mean"], 4), "A1_ci": (round(d1["ci_low"], 4), round(d1["ci_high"], 4))})
    print(rows[-1], flush=True)
print(f"formula: A2 {a2_formula.mean():.4f} | A1 {a1_formula.mean():.4f}")
res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(res.to_string(index=False))
assert abs(rows[0]["A1-formula"] - (-0.1025)) < 0.002, "control does not reproduce notebook 06 section 8: stop"
v = rows[1]
passes = v["A1-formula"] >= -0.005 and v["A2_ci"][0] > 0
print("PASSES:", passes)
if passes:
    final = models["reweighted"]
    gain = pd.Series(final.feature_importance("gain"), index=final.feature_name())
    print((gain / gain.sum()).sort_values(ascending=False).round(3).to_string())
    ranker.save(final, MODEL)
    check = ra1.head(200)[FEATS].copy()
    check["expected"] = ranker.predict(final, check)
    check.to_parquet(MODEL.with_name("ranker_r1r2_c1w_check.parquet"), index=False)
    print("saved", MODEL, "|", final.num_trees(), "trees")
