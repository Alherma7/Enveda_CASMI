"""Build the Channel 2 candidate pool (run once, offline, by the user).

Usage (repo root):  C:\\Users\\alher\\anaconda3\\envs\\casmi2026\\python.exe scripts/build_pool.py [--limit N]

Reads COCONUT (`data/raw/coconut/coconut_csv_lite-09-2026.csv`, column
`canonical_smiles`) and train's metadata only (no spectra). Writes
`data/processed/pool/{pool.parquet,fingerprints.npy,build_report.json}`.
`--limit N` builds from the first N COCONUT rows and N train structures, to
time the run before the full build.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src import config, data, pool, poolbuild  # noqa: E402

COCONUT_CSV = config.DATA_RAW_DIR / "coconut" / "coconut_csv_lite-09-2026.csv"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", type=Path, default=pool.POOL_DIR)
    args = parser.parse_args()

    coconut_smiles = pd.read_csv(COCONUT_CSV, usecols=["canonical_smiles"])["canonical_smiles"].tolist()
    train = (
        data.load_metadata(config.TRAIN_PARQUET, columns=["inchikey14", "normalized_smiles"])
        .dropna()
        .drop_duplicates("inchikey14")
    )
    if args.limit:
        coconut_smiles = coconut_smiles[: args.limit]
        train = train.head(args.limit)
    print(f"COCONUT rows: {len(coconut_smiles):,}; train structures: {len(train):,}", flush=True)

    start = time.time()
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as workers:
        coconut = workers.map(poolbuild.describe_structure, coconut_smiles, chunksize=500)
        print(f"COCONUT described in {time.time() - start:.0f}s", flush=True)
        train_desc = workers.map(poolbuild.describe_structure, train["normalized_smiles"].tolist(), chunksize=500)
        print(f"train described in {time.time() - start:.0f}s", flush=True)

    frame, fingerprints, report = poolbuild.assemble_pool(coconut, list(zip(train["inchikey14"], train_desc)))
    pool.save_pool(frame, fingerprints, args.out)
    report["seconds"] = round(time.time() - start)
    (args.out / "build_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
