"""Paired comparison of two train_ranker_gatefree.py --with-report-a runs (sheet 2026-10-20-metric-labels): per slice,
mean over molecules of the OOF ranker RR in run B minus run A, molecule-level paired bootstrap CI. Group ids match
between runs because both stack the same tables in the same order (asserted: same groups and molecules).
`--twins`: each slice is also split into molecules with a tautomer twin among their candidates and without one.

    python scripts/metric_labels_compare.py <results dir A> <results dir B> [--twins <metric_twins.parquet>] [--out <csv>]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import ranker_eval  # noqa: E402

SLICES = {"class2 (train OOF)": "class2", "class1_np": "class1_np", "A2": "class2_report_a", "A1": "class1_report_a"}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--twins", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    ga = pd.read_parquet(args.a / "oof_groups.parquet").set_index("group")
    gb = pd.read_parquet(args.b / "oof_groups.parquet").set_index("group")
    assert ga.index.equals(gb.index) and (ga["molecule"] == gb["molecule"]).all(), "runs do not share their groups"
    b2 = set(pd.read_parquet(args.a / "oof_rows_report_b.parquet", columns=["group"])["group"])
    masks = {name: (ga["regime"] == regime).to_numpy() for name, regime in SLICES.items()}
    masks["B2 (report B)"] = ga.index.isin(b2)
    with_twin = ga["molecule"].isin(set(pd.read_parquet(args.twins)["molecule"])).to_numpy() if args.twins else None
    rows = []
    for name, mask in masks.items():
        parts = [(name, mask)]
        if with_twin is not None:
            parts += [(f"{name}, with twin", mask & with_twin), (f"{name}, no twin", mask & ~with_twin)]
        for label, sel in parts:
            if sel.sum() < 2:
                continue
            a = ga[sel].groupby("molecule")["rr_ranker"].mean()
            b = gb[sel].groupby("molecule")["rr_ranker"].mean()
            rows.append({"slice": label, **ranker_eval.paired_delta(b, a), "mrr_a": float(a.mean()), "mrr_b": float(b.mean())})
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))
    if args.out is not None:
        table.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
