"""Sheet 2026-10-20-ranker-feature-families, after the pre-run review: the rebuilt tables (this Mac) differ from the
reference tables (Windows build) by float noise in FPNet columns and discrete drift on ~1-2 % of rows, so instead of
training on the rebuilt tables, their EV2 columns are joined onto the reference tables. The control arm is then the
reference run itself (results_mk_pm), bit for bit.

Per table: (molecule, draw, candidate) must be unique and the same key set in both, and `label` must agree; the output
is the reference table, rows and columns unchanged, with EV2_FEATURES appended. groups.parquet and build.json are copied.
Also reports the share of rows whose shared discrete-ish columns changed (information only).

    python scripts/merge_ev2_columns.py data/processed/ranker_gfi data/processed/ranker_gfx data/processed/ranker_gfi_ev2
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ranker_features import EV2_FEATURES  # noqa: E402

TABLES = ("tuning", "report_b", "report_a", "internal_val_np")
KEY = ["molecule", "draw", "candidate"]
DRIFT = ["lib", "frag_n_peaks", "frag_rank", "analog_score", "isdb_sim"]


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("rebuilt", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for name in TABLES:
        ref_path = args.reference / f"{name}.parquet"
        if not ref_path.exists():
            continue
        ref = pd.read_parquet(ref_path)
        new = pd.read_parquet(args.rebuilt / f"{name}.parquet",
                              columns=[*KEY, "label", *EV2_FEATURES, *[c for c in DRIFT if c in ref.columns]])
        for label, frame in (("reference", ref), ("rebuilt", new)):
            if frame.duplicated(KEY).any():
                raise SystemExit(f"{name}: duplicated keys in the {label} table")
        merged = ref[KEY + ["label"]].merge(new, on=KEY, how="outer", suffixes=("", "_new"), indicator=True)
        if not (merged["_merge"] == "both").all():
            raise SystemExit(f"{name}: key sets differ {merged['_merge'].value_counts().to_dict()}")
        if not (merged["label"] == merged["label_new"]).all():
            raise SystemExit(f"{name}: labels differ")
        joined = ref.merge(new[[*KEY, *EV2_FEATURES]], on=KEY, how="left", validate="one_to_one")
        assert len(joined) == len(ref) and joined[KEY].equals(ref[KEY])
        joined.to_parquet(args.out / f"{name}.parquet", index=False)
        check = ref[KEY + [c for c in DRIFT if c in ref.columns]].merge(new, on=KEY, suffixes=("", "_new"))
        drift = {c: round(float(((check[c] - check[f"{c}_new"]).abs() > 1e-6).mean()), 4)
                 for c in DRIFT if c in ref.columns}
        report[name] = {"rows": int(len(ref)), "share_rows_changed": drift}
        print(f"{name}: {len(ref):,} rows, keys and labels identical; drift {drift}", flush=True)
    for extra in ("groups.parquet", "build.json"):
        if (args.reference / extra).exists():
            shutil.copy(args.reference / extra, args.out / extra)
    report["_sources"] = {"reference": str(args.reference), "rebuilt": str(args.rebuilt)}
    (args.out / "merge_ev2.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
