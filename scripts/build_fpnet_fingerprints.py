"""Pool fingerprints for FPNet (run once, by the user; ~10-20 min on all cores).

Usage (repo root):
  C:\\Users\\alher\\anaconda3\\envs\\casmi2026\\python.exe scripts/build_fpnet_fingerprints.py
  ... --bits PATH --out-name fp_public.npy   # apply an external selection (the public fp_bits.npy)

Writes data/processed/fpnet/pool_fp_full.npy (10,407 bits packed, reused if present),
data/processed/fpnet/bits.npy (selection fitted on cohorts["train"]; not written with --bits)
and data/processed/pool/<out-name> (selected bits packed, aligned with pool rows).
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from src import fingerprints, fpnet_data  # noqa: E402
from src import pool as pool_mod  # noqa: E402

FULL_BYTES = (fingerprints.N_FULL + 7) // 8
CHUNK = 20_000


def packed_full(smiles: str) -> np.ndarray:
    dense = fingerprints.full_fingerprint(smiles)
    return np.packbits(dense) if dense is not None else np.zeros(FULL_BYTES, dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bits", type=Path, default=None)
    parser.add_argument("--out-name", default=pool_mod.FPNET_FP_FILE)
    args = parser.parse_args()
    start = time.time()
    pool = pool_mod.load_pool()
    n = len(pool.inchikey14)
    full_path = fpnet_data.FPNET_DIR / "pool_fp_full.npy"
    fpnet_data.FPNET_DIR.mkdir(parents=True, exist_ok=True)
    if not full_path.exists():
        full = np.lib.format.open_memmap(full_path, mode="w+", dtype=np.uint8, shape=(n, FULL_BYTES))
        with Pool(max(1, (os.cpu_count() or 2) - 1)) as workers:
            for lo in range(0, n, CHUNK):
                full[lo:lo + CHUNK] = np.stack(workers.map(packed_full, pool.smiles[lo:lo + CHUNK].tolist(), chunksize=200))
                print(f"[{time.time() - start:6.0f}s] {min(lo + CHUNK, n):,}/{n:,}", flush=True)
        full.flush()
        del full
    full = np.load(full_path, mmap_mode="r")

    if args.bits is None:
        train_rows = np.sort([pool.row_of[k] for k in fpnet_data.load_cohorts()["train"] if k in pool.row_of])
        counts = np.zeros(fingerprints.N_FULL, dtype=np.int64)
        for lo in range(0, len(train_rows), CHUNK):
            counts += np.unpackbits(full[train_rows[lo:lo + CHUNK]], axis=1, count=fingerprints.N_FULL).sum(axis=0)
        bits = fingerprints.select_bits(counts, len(train_rows))
        np.save(fpnet_data.FPNET_DIR / "bits.npy", bits)
    else:
        bits = np.load(args.bits).astype(np.int64)

    out = np.lib.format.open_memmap(pool_mod.POOL_DIR / args.out_name, mode="w+", dtype=np.uint8,
                                    shape=(n, (len(bits) + 7) // 8))
    for lo in range(0, n, CHUNK):
        dense = np.unpackbits(full[lo:lo + CHUNK], axis=1, count=fingerprints.N_FULL)[:, bits]
        out[lo:lo + CHUNK] = np.packbits(dense, axis=1)
    out.flush()
    empty = sum(int((~full[lo:lo + CHUNK].any(axis=1)).sum()) for lo in range(0, n, CHUNK))
    print(json.dumps({"structures": n, "bits": int(len(bits)), "unparsable_or_empty": empty,
                      "seconds": round(time.time() - start)}, indent=2))


if __name__ == "__main__":
    main()
