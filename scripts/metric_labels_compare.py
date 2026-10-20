"""Paired comparison of two train_ranker_gatefree.py --with-report-a runs (sheet 2026-10-20-metric-labels): per slice,
mean over molecules of the OOF ranker RR in run B minus run A, molecule-level paired bootstrap CI. Group ids match
between runs because both stack the same tables in the same order (asserted: same groups and molecules).
`--twins`: each slice is also split into molecules with a tautomer twin among their candidates and without one.
`--libhit`: A2, A1 and B2 are also split into groups whose formula top-1 (shipped gate order) has a library hit and
groups without (2026-09-30-ozer-ranker-study.md: only the second part has been seen to transfer); flag from run A's
oof_rows_report_{a,b}.parquet.

    python scripts/metric_labels_compare.py <results dir A> <results dir B> [--twins <metric_twins.parquet>] [--libhit] [--out <csv>]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import ranker, ranker_eval  # noqa: E402

TAU = 0.8
LIBHIT_SLICES = ("A2", "A1", "B2 (report B)")


def formula_top_has_lib(rows: pd.DataFrame) -> pd.Series:
    """Per group: the formula's top-1 under the shipped gate order has lib > 0 (as train_ranker_gatefree)."""
    return rows.groupby("group", sort=False).apply(
        lambda g: bool(g["lib"].to_numpy()[ranker.order_candidates(g["formula_score"].to_numpy(), g["lib"].to_numpy(),
                                                                   TAU, g["mass_error_da"].to_numpy())[0]] > 0))


SLICES = {"class2 (train OOF)": "class2", "class1_np": "class1_np", "A2": "class2_report_a", "A1": "class1_report_a"}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--twins", type=Path, default=None)
    parser.add_argument("--libhit", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    ga = pd.read_parquet(args.a / "oof_groups.parquet").set_index("group")
    gb = pd.read_parquet(args.b / "oof_groups.parquet").set_index("group")
    assert ga.index.equals(gb.index) and (ga["molecule"] == gb["molecule"]).all(), "runs do not share their groups"
    b2 = set(pd.read_parquet(args.a / "oof_rows_report_b.parquet", columns=["group"])["group"])
    masks = {name: (ga["regime"] == regime).to_numpy() for name, regime in SLICES.items()}
    masks["B2 (report B)"] = ga.index.isin(b2)
    libhit = None
    if args.libhit:
        cols = ["group", "lib", "formula_score", "mass_error_da"]
        flags = pd.concat([formula_top_has_lib(pd.read_parquet(args.a / f"oof_rows_report_{x}.parquet", columns=cols))
                           for x in ("a", "b")])
        libhit = flags.reindex(ga.index)
    with_twin = ga["molecule"].isin(set(pd.read_parquet(args.twins)["molecule"])).to_numpy() if args.twins else None
    rows = []
    for name, mask in masks.items():
        parts = [(name, mask)]
        if with_twin is not None:
            parts += [(f"{name}, with twin", mask & with_twin), (f"{name}, no twin", mask & ~with_twin)]
        if libhit is not None and name in LIBHIT_SLICES:
            known = libhit.notna().to_numpy()
            hit = libhit.fillna(False).to_numpy(bool)
            assert known[mask].all(), f"{name}: groups without rows in oof_rows_report_*"
            parts += [(f"{name}, formula top-1 has a library hit", mask & hit),
                      (f"{name}, no library hit at top-1", mask & ~hit)]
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
