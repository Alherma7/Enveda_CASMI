"""ISDB in-silico spectra -> FPNet extra training rows (plan 2026-09-30-fpnet-isdb, Task 4).
Parses data/external/isdb/isdb_lotus_pos_energySum.mgf (ISDB v5, Zenodo 14887271, CC BY 4.0), drops every
structure of the held-out cohorts (tuning, report_a, report_b, internal_val) and writes
data/processed/isdb/{isdb_pos.parquet, isdb_keys.json}.

    python scripts/build_isdb.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config, fpnet_data, isdb  # noqa: E402

MGF = ROOT / "data/external/isdb/isdb_lotus_pos_energySum.mgf"
OUT = config.DATA_PROCESSED_DIR / "isdb"


def main():
    frame, skipped = isdb.parse_mgf(MGF)
    cohorts = fpnet_data.load_cohorts()
    held = set().union(*(set(cohorts[c]) for c in ("tuning", "report_a", "report_b", "internal_val")))
    excluded = frame["inchikey14"].isin(held)
    frame = frame.loc[~excluded].reset_index(drop=True)
    pool = pd.read_parquet(config.DATA_PROCESSED_DIR / "pool/pool.parquet", columns=["inchikey14"])
    train = set(pd.read_parquet(config.TRAIN_PARQUET, columns=["inchikey14"])["inchikey14"])
    keys = sorted(set(frame["inchikey14"]))
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OUT / "isdb_pos.parquet", index=False, row_group_size=20_000)
    (OUT / "isdb_keys.json").write_text(json.dumps(keys))
    in_pool = set(pool["inchikey14"])
    print(f"parsed {len(frame) + int(excluded.sum()):,}, skipped {skipped:,}, excluded (held-out) {int(excluded.sum()):,}, "
          f"kept {len(frame):,} spectra / {len(keys):,} structures; not in pool (no target) "
          f"{sum(k not in in_pool for k in keys):,}; new vs train {sum(k not in train for k in keys):,}")


if __name__ == "__main__":
    main()
