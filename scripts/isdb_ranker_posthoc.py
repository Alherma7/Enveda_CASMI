"""ISDB on top of the gate-free ranker, step 1 (second-engine sheet 2026-10-06): no retraining.

Report A candidates are ordered by z(ranker score) + a * z(ISDB similarity) (`channel2.rank_evidence` with
`params.ranker_u = a`) and compared, paired by molecule, with the ranker alone. The ranker scores are the out-of-fold
ones `train_ranker_gatefree.py --with-report-a --c1-share 0.8` saved (each molecule scored by models that never saw
it); the ISDB similarities come from the report A tables rebuilt with `build_ranker_dataset.py --isdb`, whose rows
must line up one to one with the saved ones (checked). a = 0.5 decides (fixed before any result); 0.25 and 1.0 only
show the shape. Writes <out>/summary.csv and <out>/groups.parquet for notebook 15.

    python scripts/isdb_ranker_posthoc.py
    python scripts/isdb_ranker_posthoc.py --oof <rows.parquet> --data <c2 dir> --data-c1 <c1 dir> --out <dir>   # smoke

Step 2 (same sheet, "ISDB paso 2"): `--oof-features <rows.parquet>` adds the arm `features`, the out-of-fold scores of
the ranker trained with the ISDB block (`train_ranker_gatefree.py --isdb`), compared with the ranker alone and with the
local references isdb_0.25 (v35, the reference since 2026-10-07) and isdb_0.5 (v34); `--oof` is then the control run (`--isdb-control`) on the same tables.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import channel2, config, ranker, ranker_eval, simlib  # noqa: E402

TAU = 0.8
WEIGHTS = (0.25, 0.5, 1.0)
DECIDES = 0.5
CHECKED = ("lib", "mass_error_da", "fp_raw")
REGIMES = (("A2 (class 2)", "class2_report_a", "data"), ("A1 (class 1)", "class1_report_a", "data_c1"))


def aligned(saved: pd.DataFrame, table: pd.DataFrame, label: str) -> pd.DataFrame:
    """The rebuilt table with the saved out-of-fold score, formula score and gate flag; raises unless the rows match."""
    if len(saved) != len(table) or not np.array_equal(saved["molecule"].to_numpy(), table["molecule"].to_numpy()):
        raise ValueError(f"{label}: the rebuilt table does not have the saved rows ({len(table):,} vs {len(saved):,})")
    for column in CHECKED:
        if not np.allclose(saved[column].to_numpy(np.float64), table[column].to_numpy(np.float64), atol=1e-5):
            raise ValueError(f"{label}: column {column} differs between the rebuilt table and the saved rows")
    out = table.reset_index(drop=True).copy()
    for column in ("score", "formula_score", "gated"):
        out[column] = saved[column].to_numpy()
    return out


def with_isdb(frame: pd.DataFrame, weight: float) -> np.ndarray:
    """z(ranker score) + weight * z(ISDB similarity) within each group, as `channel2.rank_evidence` does."""
    score = frame["score"].to_numpy(np.float64)
    sims = frame["isdb_sim"].to_numpy(np.float64)
    out = np.empty(len(frame))
    start = 0
    for size in ranker.group_sizes(frame["group"].to_numpy()):
        part = slice(start, start + size)
        out[part] = channel2.standardize(score[part]) + weight * simlib.zscore(sims[part])
        start += size
    return out


def delta(groups: pd.DataFrame, column: str, base: str, label: str) -> dict:
    by_molecule = groups.groupby("molecule")[[column, base]].mean()
    return {"slice": label, "arm": column, "minus": base, **ranker_eval.paired_delta(by_molecule[column], by_molecule[base]),
            "base_mrr": float(by_molecule[base].mean())}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gf" / "results_with_ra_c1_0.8"
                        / "oof_rows_report_a.parquet")
    parser.add_argument("--data", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi")
    parser.add_argument("--data-c1", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi_c1")
    parser.add_argument("--oof-features", type=Path, default=None, help="step 2: OOF rows of the ranker with ISDB features")
    parser.add_argument("--out", type=Path, default=None, help="default <data>/posthoc")
    args = parser.parse_args(argv)
    out = args.out or args.data / "posthoc"
    out.mkdir(parents=True, exist_ok=True)
    saved = pd.read_parquet(args.oof)
    featured = None if args.oof_features is None else pd.read_parquet(args.oof_features)

    rows, per_group = [], []
    for label, regime, source in REGIMES:
        frame = aligned(saved[saved["regime"] == regime], pd.read_parquet(getattr(args, source) / "report_a.parquet"), label)
        truth = frame[frame["label"] == 1].groupby("group")["isdb_sim"].first().notna()
        groups = pd.DataFrame({"molecule": frame.groupby("group")["molecule"].first()})
        groups["regime"] = regime
        groups["truth_covered"] = truth.reindex(groups.index).to_numpy(bool)
        groups["candidates_covered"] = frame["isdb_sim"].notna().groupby(frame["group"]).mean()
        groups["formula"] = ranker_eval.group_rr(frame, frame["formula_score"].to_numpy(np.float64), TAU)
        groups["ranker"] = ranker_eval.group_rr(frame, frame["score"].to_numpy(np.float64), TAU, free=True)
        for weight in WEIGHTS:
            groups[f"isdb_{weight}"] = ranker_eval.group_rr(frame, with_isdb(frame, weight), TAU, free=True)
        if featured is not None:
            part = featured[featured["regime"] == regime]
            if len(part) != len(frame) or not np.array_equal(part["molecule"].to_numpy(), frame["molecule"].to_numpy()):
                raise ValueError(f"{label}: --oof-features does not have the rows of --oof")
            groups["features"] = ranker_eval.group_rr(frame, part["score"].to_numpy(np.float64), TAU, free=True)
        per_group.append(groups.reset_index(names="group"))

        rows.append(delta(groups, "ranker", "formula", label))  # must reproduce the saved report_a.csv
        covered = groups["truth_covered"].to_numpy()
        for weight in WEIGHTS:
            arm = f"isdb_{weight}"
            rows.append(delta(groups, arm, "ranker", label))
            if covered.any():
                rows.append(delta(groups[covered], arm, "ranker", f"{label}, truth has an ISDB spectrum"))
            if (~covered).any():
                rows.append(delta(groups[~covered], arm, "ranker", f"{label}, truth without ISDB spectrum"))
        if featured is not None:
            for base in ("ranker", "isdb_0.25", f"isdb_{DECIDES}"):
                rows.append(delta(groups, "features", base, label))
                if covered.any():
                    rows.append(delta(groups[covered], "features", base, f"{label}, truth has an ISDB spectrum"))
                if (~covered).any():
                    rows.append(delta(groups[~covered], "features", base, f"{label}, truth without ISDB spectrum"))
        print(f"{label}: {len(groups):,} groups, truth with an ISDB spectrum {covered.mean():.1%}, "
              f"candidates with one {groups['candidates_covered'].mean():.1%}", flush=True)

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    pd.concat(per_group, ignore_index=True).to_parquet(out / "groups.parquet", index=False)
    print(summary.round(4).to_string(index=False))
    decides = summary[(summary["arm"] == f"isdb_{DECIDES}") & summary["slice"].isin([r[0] for r in REGIMES])]
    print(f"\na = {DECIDES} (decides):\n" + decides.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
