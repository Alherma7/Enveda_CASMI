"""Public-ranker-style changes to the mixed Class-1 + Class-2 ranker, tuning-only OOF (report A untouched).

Variants, each measured per condition against the shipped formula with the notebook 06 folds:
  control   = notebook 06 section 8 (gated rows out of training, 16 features, natural mix) -> must
              reproduce its Class-1 delta (-0.017) or nothing below is trusted
  gated     = + gated rows in training (Class-1 truths above the gate now teach "library = truth")
  feats     = + group-relative library features and library x FPNet agreement (public notebook)
  w40/w50   = + Class-1 groups carrying 40% / 50% of the training weight
Inference keeps the gate in every variant (gated candidates first by library score)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import channel2, config, ranker, ranker_eval, ranker_features  # noqa: E402

TAU = channel2.SHIPPED_PARAMS.gate_tau
BASE = list(ranker_features.FEATURES)
EXTRA = ["lib_gap_to_max", "lib_rank", "has_lib", "lib_x_fp", "fp_agree_best_lib"]
COLS = [*BASE, "label", "group", "molecule", "draw", "gated", "mass_error_da"]
D2, D1 = config.DATA_PROCESSED_DIR / "ranker", config.DATA_PROCESSED_DIR / "ranker_c1"


def add_public_features(frame: pd.DataFrame) -> pd.DataFrame:
    g = frame.groupby("group", sort=False)
    n = g["lib"].transform("size").to_numpy(dtype=np.float64)
    denom = np.maximum(n - 1.0, 1.0)
    fp_rank_norm = (frame["fp_rank"].to_numpy(dtype=np.float64) - 1.0) / denom  # 0 = FPNet's favourite
    frame["lib_gap_to_max"] = (frame["max_lib"] - frame["lib"]).astype(np.float32)
    frame["lib_rank"] = ((g["lib"].rank(method="min", ascending=False).to_numpy() - 1.0) / denom).astype(np.float32)
    frame["has_lib"] = (frame["lib"] > 0).astype(np.float32)
    frame["lib_x_fp"] = (frame["lib"].to_numpy() * (1.0 - fp_rank_norm)).astype(np.float32)
    best_lib_row = g["lib"].idxmax()
    agree = pd.Series(1.0 - fp_rank_norm[best_lib_row.to_numpy()], index=best_lib_row.index)
    agree[g["lib"].max() <= 0] = 0.0
    frame["fp_agree_best_lib"] = frame["group"].map(agree).astype(np.float32)
    return frame


groups = pd.read_parquet(D2 / "groups.parquet")
table = {c: pd.read_parquet(D2 / f"{c}.parquet", columns=COLS) for c in ("tuning", "report_b", "internal_val_np")}
clean_groups = groups[groups["cohort"].isin(["tuning", "report_b"])]
extra_set = set(groups.loc[groups["cohort"] == "internal_val_np", "molecule"])  # USE_EXTRA = True (notebook 06)
offset = int(groups["group"].max()) + 1
groups1 = pd.read_parquet(D1 / "groups.parquet").assign(group=lambda d: d["group"] + offset)
table1 = {c: pd.read_parquet(D1 / f"{c}.parquet", columns=COLS).assign(group=lambda d: d["group"] + offset)
          for c in ("tuning", "internal_val_np")}
g1_clean = groups1[groups1["cohort"] == "tuning"]

c2 = pd.concat([table["tuning"], table["report_b"], table["internal_val_np"]], ignore_index=True).assign(cond=2)
c1 = pd.concat([table1["tuning"], table1["internal_val_np"]], ignore_index=True).assign(cond=1)
mixed = add_public_features(pd.concat([c2, c1], ignore_index=True))

folds = ranker_eval.assign_folds(clean_groups["molecule"])
formula2 = ranker_eval.molecule_rr(clean_groups, clean_groups.set_index("group")["formula_rr"])
g1_scored = g1_clean[g1_clean["molecule"].isin(set(folds))]
formula1 = ranker_eval.molecule_rr(g1_scored, g1_scored.set_index("group")["formula_rr"])


def weights(frame: pd.DataFrame, class1_share) -> np.ndarray | None:
    if class1_share is None:
        return None
    cond = frame["cond"].to_numpy()
    groups_per_cond = frame.groupby("cond")["group"].nunique()
    per_group = {1: class1_share / groups_per_cond[1], 2: (1.0 - class1_share) / groups_per_cond[2]}
    w = np.where(cond == 1, per_group[1], per_group[2])
    return w / w.mean()


def train(frame, features, valid, class1_share):
    import lightgbm as lgb

    def ds(f, ref=None):
        return lgb.Dataset(f[features].to_numpy(np.float32), label=f["label"].to_numpy(),
                           group=ranker.group_sizes(f["group"].to_numpy()), weight=weights(f, class1_share),
                           feature_name=features, reference=ref, free_raw_data=False)

    train_set = ds(frame)
    return lgb.train(ranker.PARAMS, train_set, num_boost_round=2000, valid_sets=[ds(valid, train_set)],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


def run(features, include_gated, class1_share):
    n = max(folds.values()) + 1
    row_fold = mixed["molecule"].map(folds)
    trainable = np.ones(len(mixed), bool) if include_gated else ~mixed["gated"].to_numpy(bool)
    parts, iters = [], []
    for k in range(n):
        v = (k + 1) % n
        train_mols = {m for m, f in folds.items() if f not in (k, v)} | extra_set
        in_train = mixed["molecule"].isin(train_mols).to_numpy() & trainable
        in_valid = (row_fold == v).to_numpy() & trainable
        model = train(mixed[in_train], features, mixed[in_valid], class1_share)
        iters.append(model.best_iteration)
        test = mixed[(row_fold == k).to_numpy()]
        scores = model.predict(test[features].to_numpy(np.float32), num_iteration=model.best_iteration)
        parts.append(ranker_eval.group_rr(test, scores, TAU))
    rr = pd.concat(parts)
    d2 = ranker_eval.paired_delta(ranker_eval.molecule_rr(clean_groups, rr), formula2)
    d1 = ranker_eval.paired_delta(ranker_eval.molecule_rr(g1_scored, rr), formula1)
    return d2, d1, iters


VARIANTS = {
    "control": (BASE, False, None),
    "gated": (BASE, True, None),
    "feats": (BASE + EXTRA, True, None),
    "w40": (BASE + EXTRA, True, 0.40),
    "w50": (BASE + EXTRA, True, 0.50),
}
print(f"C2 molecules {len(formula2)} (formula {formula2.mean():.4f}) | C1 molecules {len(formula1)} "
      f"(formula {formula1.mean():.4f}) | natural C1 group share "
      f"{mixed.loc[mixed.cond == 1, 'group'].nunique() / mixed['group'].nunique():.3f}", flush=True)
rows = []
for name, (features, gated, share) in VARIANTS.items():
    d2, d1, iters = run(features, gated, share)
    rows.append({"variant": name, "C2": round(d2["mean"], 4), "C2_ci": (round(d2["ci_low"], 4), round(d2["ci_high"], 4)),
                 "C1": round(d1["mean"], 4), "C1_ci": (round(d1["ci_low"], 4), round(d1["ci_high"], 4)),
                 "iters": iters})
    print(rows[-1], flush=True)
    if name == "control":
        assert abs(d1["mean"] - (-0.0170)) < 0.002, "control does not reproduce notebook 06 section 8: stop"
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).to_string(index=False))
