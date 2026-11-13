"""PubChem documentation counts ("popularity") for every pool structure (decision log 2026-10-13 item 19,
status plan 2026-10-12 phase 2.3; host 2026-10-14: per-compound CID-SID / CID-PMID / CID-Patent counts are allowed
as ranking features).

Streams the official PubChem FTP files (Compound/Extras, public domain) without storing them, so it needs no disk:
CID-InChI-Key.gz maps CIDs to InChIKey first blocks (the metric's identity); every CID whose first block is a pool
key is kept; CID-SID.gz, CID-PMID.gz and CID-Patent.gz are then counted per kept CID (one line = one record).
Per pool key: the number of CIDs and, for each count, the sum and the max over its CIDs (stereoisomers, charge and
isotope variants share a first block).

Resumable: each stage writes its own file under --out and is skipped when that file exists.

    python scripts/build_pubchem_popularity.py [--out data/processed/popularity] [--limit-lines N]

Output: <out>/pool_popularity.parquet (inchikey14, n_cid, sid_sum, sid_max, pmid_sum, pmid_max, patent_sum,
patent_max), every pool key (zeros when not in PubChem).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.pubchem_ftp import stream  # noqa: E402

COUNTS = {"sid": "CID-SID.gz", "pmid": "CID-PMID.gz", "patent": "CID-Patent.gz"}


def map_cids(pool_keys: np.ndarray, out: Path, limit: int | None) -> pd.DataFrame:
    path = out / "cid_to_pool.parquet"
    if path.exists():
        return pd.read_parquet(path)
    keys = pd.Index(pool_keys)
    parts, n, t0 = [], 0, time.time()
    for chunk in stream("CID-InChI-Key.gz", [0, 2], limit):
        n += len(chunk)
        key14 = chunk[2].str.slice(0, 14)
        pos = keys.get_indexer(key14)
        keep = pos >= 0
        parts.append(pd.DataFrame({"cid": chunk.loc[keep, 0].astype(np.int64).to_numpy(), "pool": pos[keep]}))
        print(f"  InChIKey lines {n:,}, kept CIDs {sum(map(len, parts)):,}, {time.time() - t0:.0f} s", flush=True)
    frame = pd.concat(parts, ignore_index=True).sort_values("cid", ignore_index=True)
    frame.to_parquet(path)
    return frame


def count_file(kind: str, cids: np.ndarray, out: Path, limit: int | None) -> np.ndarray:
    """Lines per kept CID (aligned with the sorted `cids`)."""
    path = out / f"counts_{kind}.npy"
    if path.exists():
        return np.load(path)
    counts = np.zeros(len(cids), dtype=np.int64)
    n, t0 = 0, time.time()
    for chunk in stream(COUNTS[kind], [0], limit):
        n += len(chunk)
        c = pd.to_numeric(chunk[0], errors="coerce").dropna().astype(np.int64).to_numpy()
        pos = np.searchsorted(cids, c)
        pos[pos == len(cids)] = 0
        hit = cids[pos] == c
        counts += np.bincount(pos[hit], minlength=len(cids))
        print(f"  {kind} lines {n:,}, counted {counts.sum():,}, {time.time() - t0:.0f} s", flush=True)
    np.save(path, counts)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/popularity")
    parser.add_argument("--limit-lines", type=int, default=None, help="smoke test: read only this many lines per file")
    parser.add_argument("--extra-pool", type=Path, default=None,
                        help="extra_pool.parquet of scripts/build_pubchemlite_pool.py: count ONLY its keys (PubChemLite sheet "
                             "2026-11-13), so the pool's own counts stay those v43 ships; pass a new --out")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pool_keys = pd.read_parquet(ROOT / "data/processed/pool/pool.parquet", columns=["inchikey14"])["inchikey14"]
    if args.extra_pool is not None:
        if args.out == ROOT / "data/processed/popularity":
            raise SystemExit("--extra-pool needs its own --out (the cached CID map there is for the pool alone)")
        pool_keys = pd.read_parquet(args.extra_pool, columns=["inchikey14"])["inchikey14"]
    pool_keys = pool_keys.drop_duplicates().to_numpy()
    print(f"pool keys: {len(pool_keys):,}")
    cid_map = map_cids(pool_keys, args.out, args.limit_lines)
    cids = cid_map["cid"].to_numpy()
    print(f"CIDs mapped to pool keys: {len(cids):,} ({cid_map['pool'].nunique():,} keys)")
    result = pd.DataFrame({"inchikey14": pool_keys})
    result["n_cid"] = np.bincount(cid_map["pool"], minlength=len(pool_keys))
    for kind in COUNTS:
        counts = count_file(kind, cids, args.out, args.limit_lines)
        by = pd.DataFrame({"pool": cid_map["pool"].to_numpy(), "c": counts}).groupby("pool")["c"]
        result[f"{kind}_sum"] = by.sum().reindex(range(len(pool_keys)), fill_value=0).to_numpy()
        result[f"{kind}_max"] = by.max().reindex(range(len(pool_keys)), fill_value=0).to_numpy()
    result.to_parquet(args.out / "pool_popularity.parquet")
    print(result.describe().round(1).to_string())
    print("share with >= 1 PMID:", round(float((result["pmid_sum"] > 0).mean()), 3),
          "| in PubChem:", round(float((result["n_cid"] > 0).mean()), 3))


if __name__ == "__main__":
    main()
