"""Rank fusion of our two engines, premise check (plan docs/research/2026-10-12-status-and-plan.md, phase 2.1): no
retraining, no GPU, saved tables only.

The two engines order the same candidates of every group:
  reference   z(ranker) + 0.25 * z(ISDB), score only                      the local form of kernel v35
  formula     formula score + 8 * centred ISDB term, library gate at 0.8  the local form of kernel v29
and the fused order is the public recipe (reciprocal-rank sum, seyitkaangunes' fusion notebook; constants not tuned):
  fuse_<a>    1 / (3 + rank in reference) + a / (3 + rank in formula), only in groups whose best library match is
              below 0.9 (the reference order elsewhere); a = 0.6 decides, 0.3 and 1.0 only show the shape
  fuse_0.6_all   the same in every group
compared paired by molecule with the reference on report A (A2 = class 2, A1 = class 1) and report B (B2). The ranker
scores are the out-of-fold ones of `train_ranker_gatefree.py ... --tag _with_ra_ctrl_rb`.

Rule fixed in the plan before any result: fusion enters the phase-2 bundle if B2 >= +0.005 and A1 >= -0.005.

    python scripts/rank_fusion_premise.py

Writes data/processed/ranker_gfi/fusion/{summary.csv, groups.parquet} for notebook 22.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import channel2, config, ranker, ranker_eval, simlib  # noqa: E402
from isdb_ranker_posthoc import TAU, aligned, delta  # noqa: E402

ISDB_RANKER_U = 0.25  # kernel v35
ISDB_FORMULA_U = 8.0  # kernel v29
K = 3  # rank offset of the public recipe
WEIGHTS = (0.3, 0.6, 1.0)
DECIDES = 0.6
LIB_OFF = 0.9
B2_BAR, A1_BAR = 0.005, -0.005
# label, table directory argument, table file, saved rows file, regime of the saved rows
SLICES = (("A2 (class 2)", "data", "report_a.parquet", "oof_rows_report_a.parquet", "class2_report_a"),
          ("A1 (class 1)", "data_c1", "report_a.parquet", "oof_rows_report_a.parquet", "class1_report_a"),
          ("B2 (class 2)", "data", "report_b.parquet", "oof_rows_report_b.parquet", "class2"))


def ranks(order: np.ndarray) -> np.ndarray:
    """1-based rank of every candidate given the order (best first)."""
    out = np.empty(len(order), dtype=np.float64)
    out[order] = np.arange(1, len(order) + 1)
    return out


def arm_scores(frame: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """({arm: score per row, to be ordered score-only}, per-group facts about the two engines)."""
    score = frame["score"].to_numpy(np.float64)
    formula = frame["formula_score"].to_numpy(np.float64)
    isdb = frame["isdb_sim"].to_numpy(np.float64)
    lib = frame["lib"].to_numpy(np.float64)
    mass_error = frame["mass_error_da"].to_numpy(np.float64)
    label = frame["label"].to_numpy()
    names = ["reference", "formula_isdb", *(f"fuse_{a}" for a in WEIGHTS), f"fuse_{DECIDES}_all"]
    out = {name: np.empty(len(frame)) for name in names}
    facts = []
    start = 0
    for size in ranker.group_sizes(frame["group"].to_numpy()):
        part = slice(start, start + size)
        reference = channel2.standardize(score[part]) + ISDB_RANKER_U * simlib.zscore(isdb[part])
        r_ref = ranks(ranker.order_candidates_free(reference, mass_error[part]))
        r_formula = ranks(ranker.order_candidates(formula[part] + ISDB_FORMULA_U * simlib.centre(isdb[part]), lib[part],
                                                  TAU, mass_error[part]))
        out["reference"][part] = -r_ref
        out["formula_isdb"][part] = -r_formula
        strong = lib[part].max() >= LIB_OFF
        for a in WEIGHTS:
            fused = 1.0 / (K + r_ref) + a / (K + r_formula) - 1e-9 * r_ref  # ties go to the reference order
            out[f"fuse_{a}"][part] = -r_ref if strong else fused
            if a == DECIDES:
                out[f"fuse_{DECIDES}_all"][part] = fused
        truth = np.flatnonzero(label[part] == 1)
        facts.append({"same_top1": bool(np.argmin(r_ref) == np.argmin(r_formula)), "strong_lib": bool(strong),
                      "truth_rank_reference": float(r_ref[truth[0]]) if len(truth) else np.nan,
                      "truth_rank_formula": float(r_formula[truth[0]]) if len(truth) else np.nan})
        start += size
    return out, pd.DataFrame(facts)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi")
    parser.add_argument("--data-c1", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi_c1")
    parser.add_argument("--oof", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi" / "results_with_ra_ctrl_rb")
    parser.add_argument("--out", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi" / "fusion")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    rows, per_group = [], []
    for label, source, table, saved_file, regime in SLICES:
        saved = pd.read_parquet(args.oof / saved_file)
        frame = aligned(saved[saved["regime"] == regime], pd.read_parquet(getattr(args, source) / table), label)
        arms, facts = arm_scores(frame)
        groups = pd.DataFrame({"molecule": frame.groupby("group", sort=False)["molecule"].first()})
        if not np.array_equal(groups.index.to_numpy(), pd.unique(frame["group"])):
            raise ValueError(f"{label}: groups are not contiguous in the table")
        groups["slice"] = label
        for column in facts.columns:
            groups[column] = facts[column].to_numpy()
        for name, scores in arms.items():
            groups[name] = ranker_eval.group_rr(frame, scores, TAU, free=True).reindex(groups.index).to_numpy()
        per_group.append(groups.reset_index(names="group"))

        weak = ~groups["strong_lib"].to_numpy()
        rows.append(delta(groups, "formula_isdb", "reference", label))
        for arm in arms:
            if arm in ("reference", "formula_isdb"):
                continue
            rows.append(delta(groups, arm, "reference", label))
            if weak.any() and not arm.endswith("_all"):
                rows.append(delta(groups[weak], arm, "reference", f"{label}, best library match < {LIB_OFF}"))
        print(f"{label}: {len(groups):,} groups, {groups['molecule'].nunique()} molecules; best library match >= "
              f"{LIB_OFF}: {groups['strong_lib'].mean():.1%}; the two engines agree on the first candidate: "
              f"{groups['same_top1'].mean():.1%}; truth first: reference "
              f"{(groups['truth_rank_reference'] == 1).mean():.1%}, formula {(groups['truth_rank_formula'] == 1).mean():.1%}, "
              f"either {((groups['truth_rank_reference'] == 1) | (groups['truth_rank_formula'] == 1)).mean():.1%}", flush=True)

    summary = pd.DataFrame(rows)
    summary.to_csv(args.out / "summary.csv", index=False)
    pd.concat(per_group, ignore_index=True).to_parquet(args.out / "groups.parquet", index=False)
    print(summary.round(4).to_string(index=False))
    pick = summary[(summary["arm"] == f"fuse_{DECIDES}") & (summary["minus"] == "reference")].set_index("slice")["mean"]
    a1, b2 = pick["A1 (class 1)"], pick["B2 (class 2)"]
    print(f"\na = {DECIDES} (decides), fusion - reference: B2 {b2:+.4f} (>= {B2_BAR:+.3f}: {b2 >= B2_BAR}); "
          f"A1 {a1:+.4f} (>= {A1_BAR:+.3f}: {a1 >= A1_BAR}) -> {'ENTERS the bundle' if b2 >= B2_BAR and a1 >= A1_BAR else 'does NOT enter the bundle'}")


if __name__ == "__main__":
    main()
