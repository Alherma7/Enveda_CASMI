"""Build the FPNet spectra store from train.parquet (run once, by the user; reads one
row group at a time, peak RSS ~1 GB).

Usage (repo root): C:\\Users\\alher\\anaconda3\\envs\\casmi2026\\python.exe scripts/build_spectra_store.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, spectra_store  # noqa: E402

if __name__ == "__main__":
    start = time.time()
    n = spectra_store.build_store(config.TRAIN_PARQUET, spectra_store.STORE_DIR,
                                  log=lambda m: print(f"[{time.time() - start:6.0f}s] {m}", flush=True))
    print(f"done: {n:,} rows in {time.time() - start:.0f}s -> {spectra_store.STORE_DIR}")
