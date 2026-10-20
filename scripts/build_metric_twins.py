"""Tautomer twins of the answers in the ranker tables (docs/research/2026-10-20-metric-labels-sheet.md; logic in
src/metric_labels.py). Reads every cohort table of ranker_gfi and ranker_gfi_c1, writes <data>/metric_twins.parquet
(molecule, candidate) and metric_twins.json (per table: molecules, molecules with a twin, twin rows, their library
score). Minutes on CPU: only candidates at the answer's neutral mass are canonicalized.

    python scripts/build_metric_twins.py
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config, evaluate, metric_labels  # noqa: E402

COHORTS = ("tuning", "report_b", "internal_val_np", "report_a")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dirs", type=Path, nargs="+",
                        default=[config.DATA_PROCESSED_DIR / "ranker_gfi", config.DATA_PROCESSED_DIR / "ranker_gfi_c1"])
    parser.add_argument("--out", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi")
    args = parser.parse_args(argv)
    pool = pd.read_parquet(config.DATA_PROCESSED_DIR / "pool/pool.parquet", columns=["inchikey14", "smiles", "neutral_mass"])
    pool = pool.drop_duplicates("inchikey14").set_index("inchikey14")
    tables = {f"{d.name}/{c}": d / f"{c}.parquet" for d in args.dirs for c in COHORTS if (d / f"{c}.parquet").exists()}
    frames = {name: pd.read_parquet(path, columns=["group", "molecule", "candidate", "label", "lib"])
              for name, path in tables.items()}
    pairs = pd.concat([f[["molecule", "candidate"]] for f in frames.values()]).drop_duplicates()
    twins = metric_labels.twin_pairs(pairs, pool["smiles"], pool["neutral_mass"], evaluate.canonicalize_to_inchikey14)
    twins.to_parquet(args.out / "metric_twins.parquet", index=False)
    stats = {}
    for name, frame in frames.items():
        rows = frame.merge(twins, on=["molecule", "candidate"])
        stats[name] = {"molecules": int(frame["molecule"].nunique()),
                       "molecules_with_twin": int(rows["molecule"].nunique()),
                       "groups_with_twin": int(rows["group"].nunique()), "groups": int(frame["group"].nunique()),
                       "twin_rows": int(len(rows)),
                       "twin_rows_lib_pos": round(float((rows["lib"] > 0).mean()), 3) if len(rows) else None,
                       "twin_rows_lib_ge_0.8": round(float((rows["lib"] >= 0.8).mean()), 3) if len(rows) else None}
    stats["_twin_pairs"] = int(len(twins))
    (args.out / "metric_twins.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
