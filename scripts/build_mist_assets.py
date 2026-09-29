"""Pool assets for the MIST view (plan Task 4): per pool row (pool.parquet order) the neutral formula
and the packed Morgan-4096 fingerprint. Runs in the user's terminal (~727k RDKit parses):
python scripts/build_mist_assets.py [--limit N]"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config, mist_view  # noqa: E402

def _quiet_rdkit():
    RDLogger.DisableLog("rdApp.*")  # one parse warning per odd pool SMILES floods the terminal


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    pool_dir = config.DATA_PROCESSED_DIR / "pool"
    smiles = pd.read_parquet(pool_dir / "pool.parquet", columns=["smiles"])["smiles"].tolist()[: args.limit]
    t0 = time.time()
    with Pool(8, initializer=_quiet_rdkit) as workers:
        results = workers.map(mist_view.formula_and_morgan, smiles, chunksize=2000)
    formulas = np.array([f for f, _ in results], dtype=str)
    morgan = np.stack([m for _, m in results])
    suffix = "" if args.limit is None else f".limit{args.limit}"
    np.save(pool_dir / (mist_view.FORMULA_FILE + suffix), formulas)
    np.save(pool_dir / (mist_view.MORGAN_FILE + suffix), morgan)
    print(f"{len(smiles):,} structures in {time.time() - t0:.0f}s; unparseable {int((formulas == '').sum())}; "
          f"distinct formulas {len(set(formulas)):,}")
