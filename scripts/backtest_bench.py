"""Backtest the isomer bench on submissions whose LB is known (plan 2026-09-30-isomer-bench, Task 2)."""
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import bench, ranker, ranker_eval  # noqa: E402

D2, D1, DIAG = ROOT / "data/processed/ranker", ROOT / "data/processed/ranker_c1", ROOT / "data/processed/diagnosis"
OUT = ROOT / "data/processed/bench"
OUT.mkdir(parents=True, exist_ok=True)
TAU = 0.8
cohorts = json.loads((ROOT / "data/processed/fpnet/cohorts.json").read_text())
meta = pd.read_parquet(ROOT / "data/raw/train.parquet", columns=["inchikey14", "ingest_lib"])
source = bench.molecule_sources(meta, cohorts)
del meta
rows, sizes = [], []


def record(pair, lb_delta, slice_, condition, kind, rr_a, rr_b, weights=None, keys=None):
    """rr_a / rr_b: RR Series on the same index -- (molecule, draw) MultiIndex, or group ids mapped to
    (molecule, draw) by `keys`. CI on molecule means (draws are not independent); LB SE from the
    within-draw variance (the test is one draw); `weights` (per group) only reweight the mean."""
    diff = rr_b - rr_a.reindex(rr_b.index)
    if keys is not None:
        md = keys.reindex(diff.index)
        by_md = pd.Series(diff.to_numpy(), index=pd.MultiIndex.from_arrays([md["molecule"], md["draw"]]))
    else:
        by_md = diff
    mol_diff = by_md.groupby(level=0).mean()
    d = ranker_eval.paired_delta(mol_diff, pd.Series(0.0, index=mol_diff.index))
    if weights is not None:
        d["mean"] = bench.weighted_mean(diff, weights)
    rows.append({"pair": pair, "lb_delta": lb_delta, "slice": slice_, "condition": condition, "kind": kind,
                 **d, "lb_se": bench.lb_paired_se_single_draw(by_md)})


# 1. diagnosis tables (report A = timstof_np, report B): full lists, per molecule averaged over draws
DIAG_PAIRS = [("s2 v0->v0.5", ("public_s2", 0.0), ("public_s2", 0.5), 0.031),
              ("s2 v0.5->v1", ("public_s2", 0.5), ("public_s2", 1.0), 0.008),
              ("s2 v1->v2", ("public_s2", 1.0), ("public_s2", 2.0), 0.014),
              ("s2 v2->v4", ("public_s2", 2.0), ("public_s2", 4.0), 0.005),
              ("s2 v0->v1", ("public_s2", 0.0), ("public_s2", 1.0), 0.039),
              ("s2 v0->v2", ("public_s2", 0.0), ("public_s2", 2.0), 0.053),
              ("s2 v0->v4", ("public_s2", 0.0), ("public_s2", 4.0), 0.058),
              ("s2m1 vs s2 v4", ("public_s2", 4.0), ("public_s2m1", 4.0), 0.004),
              ("all vs s2 v1", ("public_s2", 1.0), ("all", 1.0), -0.015)]
for tag, condition, slice_ in [("A2", "class2", "timstof_np"), ("A1", "class1", "timstof_np"), ("B2", "class2", "report_b")]:
    t = pd.read_parquet(DIAG / f"{tag}.parquet")
    t = t[t["variant"] == "base"]
    for pair, a, b, lb in DIAG_PAIRS:
        ra = t[(t.model == a[0]) & (t.v == a[1])].set_index(["molecule", "draw"])["rr"]
        rb = t[(t.model == b[0]) & (t.v == b[1])].set_index(["molecule", "draw"])["rr"]
        record(pair, lb, slice_, condition, "full", ra, rb)


# 2. ranker tables: formula v2 vs v4 on every source (full + panel), rankers on report_a only
def load(d, cohort):
    return pd.read_parquet(d / f"{cohort}.parquet")


target = pd.read_parquet(D1 / "timstof_truth_lib.parquet")["truth_lib"].to_numpy()
groups1 = pd.read_parquet(D1 / "groups.parquet")
MODELS = {"ranker with-lib": ("ranker_r1r2.txt", -0.070), "ranker no-lib": ("ranker_r1r2_nolib.txt", -0.020),
          "ranker c1w": ("ranker_r1r2_c1w.txt", -0.004)}
ONLY = os.environ.get("BENCH_ONLY")  # smoke runs: a single cohort name
for d, condition, cohort_list in [(D2, "class2", ["tuning", "report_b", "report_a"]),
                                  (D1, "class1", ["tuning", "report_a"])]:
    # per-group RR of every scorer, pooled over cohorts so a source spans tuning + report_b
    rr = {"full": {}, "panel": {}}
    rivals, mol_of_parts, weight_parts = [], [], []
    for cohort in cohort_list:
        if ONLY and cohort != ONLY:
            continue
        frame = load(d, cohort)
        v4, v2 = bench.formula_scores(frame, 4.0), bench.formula_scores(frame, 2.0)
        panel = frame.loc[bench.build_panel(frame, v4, TAU).index]
        if condition == "class1":
            gids = frame["group"].unique()
            weight_parts.append(bench.class1_weights(groups1[groups1["group"].isin(set(gids))], target)
                                if cohort == "tuning" else pd.Series(1.0, index=gids))
        scorers = {"formula v4": v4, "formula v2": v2}
        if cohort == "report_a":
            for name, (fname, _) in MODELS.items():
                scorers[name] = ranker.predict(ranker.load(ROOT / "models/ranker" / fname), frame)
        for kind, part in [("full", frame), ("panel", panel)]:
            pos = frame.index.get_indexer(part.index)
            for n, s in scorers.items():
                rr[kind].setdefault(n, []).append(ranker_eval.group_rr(part, s[pos], TAU))
        rivals.append(panel.groupby("group").size() - 1)
        mol_of_parts.append(frame.groupby("group")[["molecule", "draw"]].first())
        print(condition, cohort, "done", flush=True)
    if not mol_of_parts:
        continue
    keys = pd.concat(mol_of_parts)
    mol_src = keys["molecule"].map(source)
    assert mol_src.index.is_unique, "group ids repeat across cohorts"
    rivals = pd.concat(rivals)
    weights = pd.concat(weight_parts) if weight_parts else None
    for kind in ("full", "panel"):
        pooled = {n: pd.concat(parts) for n, parts in rr[kind].items()}
        for src_name in sorted(mol_src.dropna().unique()):
            groups_in = mol_src.index[mol_src == src_name].intersection(pooled["formula v4"].index)
            sel = {n: r.reindex(groups_in).dropna() for n, r in pooled.items()}
            w = None if weights is None else weights.reindex(groups_in)
            record("r1r2 v2->v4", 0.014, src_name, condition, kind, sel["formula v2"], sel["formula v4"], w, keys)
            for name, (_, lb) in MODELS.items():
                if len(sel.get(name, ())):
                    record(name, lb, src_name, condition, kind, sel["formula v4"], sel[name], w, keys)
            if kind == "panel":
                sizes.append({"condition": condition, "source": src_name, "groups": len(groups_in),
                              "median_rivals": float(rivals.reindex(groups_in).median())})

pd.DataFrame(rows).to_csv(OUT / "backtest.csv", index=False)
pd.DataFrame(sizes).to_csv(OUT / "panel_sizes.csv", index=False)
print(pd.DataFrame(rows).groupby(["pair", "condition", "kind"])[["mean", "lb_delta"]].mean().round(4).to_string())
