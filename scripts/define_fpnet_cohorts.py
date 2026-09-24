"""Freeze sub-project B's cohorts and FPNet training keys (run once, by the user).

Usage (repo root): C:\\Users\\alher\\anaconda3\\envs\\casmi2026\\python.exe scripts/define_fpnet_cohorts.py
Reads train metadata (2 columns) and the pool; writes data/processed/fpnet/cohorts.json.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import class2eval, config, data, fpnet_data  # noqa: E402
from src import pool as pool_mod  # noqa: E402


def main() -> None:
    meta = data.load_metadata(config.TRAIN_PARQUET, columns=["inchikey14", "ingest_lib"])
    pool = pool_mod.load_pool()
    tuning = class2eval.tuning_cohort(meta)
    report_a = class2eval.report_cohort(meta)
    report_b = class2eval.report_b_cohort(meta, pool, exclude=set(tuning) | set(report_a))
    evaluation = {"tuning": tuning, "report_a": report_a, "report_b": report_b}
    train, val = fpnet_data.internal_split(fpnet_data.training_keys(meta["inchikey14"].dropna().unique(), evaluation))
    fpnet_data.assert_no_leak(set(train) | set(val), evaluation)
    fpnet_data.save_cohorts(fpnet_data.COHORTS_JSON, {**evaluation, "train": train, "internal_val": val})
    for name, keys in {**evaluation, "train": train, "internal_val": val}.items():
        print(f"{name}: {len(keys):,}")


if __name__ == "__main__":
    main()
