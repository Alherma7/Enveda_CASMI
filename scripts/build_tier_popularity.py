"""PubChem popularity for every row of the PubChem tier (sheet docs/research/2026-10-20-pubchem-channel-popularity-sheet.md;
logic in src/tier_popularity.py). Streams the official PubChem FTP files (src/pubchem_ftp.py, no disk for them):

    1. tier SMILES -> hashes                      (tier_hash.npy)
    2. CID-SMILES: CID -> tier row, exact SMILES   (cid_row.npy)
    3. CID-InChI-Key: CID -> first-block hash      (cid_key.npy)
    4. every CID sharing a matched key -> its row
    5. CID-SID, CID-PMID: lines per CID            (cid_sid.npy, cid_pmid.npy)

Each stage writes its file under --work and is skipped when it exists. Output under --out: tier_sid.npy, tier_pmid.npy
(uint32, summed over the row's CIDs), tier_pop.npy (float16 term, aligned with pc_mass.npy) and tier_popularity.json.
Needs ~8 GB of RAM (per-CID arrays); run as a Kaggle CPU kernel with internet (kaggle/tier_popularity/).

    python scripts/build_tier_popularity.py --tier <dir with pc_mass.npy> --out <dir> [--work <dir>] [--limit-lines N]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import tier_popularity as tp  # noqa: E402
from src.pubchem_ftp import stream  # noqa: E402

MAX_CID = 250_000_000
ROWS_PER_BLOCK = 2_000_000


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tier_hashes(tier: Path, work: Path) -> np.ndarray:
    path = work / "tier_hash.npy"
    if path.exists():
        return np.load(path)
    off = np.load(tier / "pc_off.npy", mmap_mode="r")
    blob = np.memmap(tier / "pc_smiles.bin", dtype=np.uint8, mode="r")
    n = len(off) - 1
    out = np.empty(n, dtype=np.uint64)
    for a in range(0, n, ROWS_PER_BLOCK):
        b = min(n, a + ROWS_PER_BLOCK)
        o = np.asarray(off[a:b + 1]).astype(np.int64)
        raw = bytes(blob[o[0]:o[-1]])
        out[a:b] = tp.hashes(raw[x - o[0]:y - o[0]].decode("ascii") for x, y in zip(o[:-1], o[1:]))
        log(f"tier hashes {b:,} / {n:,}")
    np.save(path, out)
    return out


def cid_rows(index: tp.HashIndex, work: Path, limit) -> np.ndarray:
    path = work / "cid_row.npy"
    if path.exists():
        return np.load(path)
    out = np.full(MAX_CID, -1, dtype=np.int32)
    n = hit = 0
    for chunk in stream("CID-SMILES.gz", [0, 1], limit):
        cid = pd.to_numeric(chunk[0], errors="coerce")
        ok = cid.notna().to_numpy() & chunk[1].notna().to_numpy()
        cid = cid[ok].astype(np.int64).to_numpy()
        assert len(cid) == 0 or cid.max() < MAX_CID, cid.max()
        rows = index.lookup(tp.hashes(chunk[1][ok]))
        found = rows >= 0
        out[cid[found]] = rows[found]
        n, hit = n + len(chunk), hit + int(found.sum())
        log(f"CID-SMILES lines {n:,}, matched {hit:,}")
    np.save(path, out)
    return out


def cid_keys(work: Path, limit) -> np.ndarray:
    path = work / "cid_key.npy"
    if path.exists():
        return np.load(path)
    out = np.zeros(MAX_CID, dtype=np.uint64)
    n = 0
    for chunk in stream("CID-InChI-Key.gz", [0, 2], limit):
        cid = pd.to_numeric(chunk[0], errors="coerce")
        ok = cid.notna().to_numpy() & chunk[2].notna().to_numpy()
        cid = cid[ok].astype(np.int64).to_numpy()
        assert len(cid) == 0 or cid.max() < MAX_CID, cid.max()
        h = tp.hashes(chunk[2][ok].str.slice(0, 14))
        h[h == 0] = 1  # 0 means "no key"
        out[cid] = h
        n += len(chunk)
        log(f"CID-InChI-Key lines {n:,}")
    np.save(path, out)
    return out


def cid_counts(kind: str, name: str, work: Path, limit) -> np.ndarray:
    path = work / f"cid_{kind}.npy"
    if path.exists():
        return np.load(path)
    out = np.zeros(MAX_CID, dtype=np.uint32)
    n = 0
    for chunk in stream(name, [0], limit):
        cid = pd.to_numeric(chunk[0], errors="coerce").dropna().astype(np.int64).to_numpy()
        assert len(cid) == 0 or cid.max() < MAX_CID, cid.max()
        u, c = np.unique(cid, return_counts=True)
        out[u] += c.astype(np.uint32)
        n += len(chunk)
        log(f"{name} lines {n:,}")
    np.save(path, out)
    return out


def main() -> None:
    global MAX_CID
    parser = argparse.ArgumentParser()
    parser.add_argument("--tier", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=None)
    parser.add_argument("--limit-lines", type=int, default=None, help="smoke test: read only this many lines per file")
    parser.add_argument("--max-cid", type=int, default=MAX_CID, help="size of the per-CID arrays (smoke test: small)")
    args = parser.parse_args()
    MAX_CID = args.max_cid
    work = args.work or args.out
    work.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    hashes = tier_hashes(args.tier, work)
    n_rows = len(hashes)
    log(f"tier rows: {n_rows:,}, distinct SMILES hashes: {len(np.unique(hashes)):,}")
    by_smiles = cid_rows(tp.HashIndex(hashes), work, args.limit_lines)
    del hashes
    keys = cid_keys(work, args.limit_lines)
    rows = tp.spread(by_smiles, keys)
    stats = {
        "tier_rows": n_rows,
        "rows_matched_by_smiles": int(len(np.unique(by_smiles[by_smiles >= 0]))),
        "cids_matched_by_smiles": int((by_smiles >= 0).sum()),
        "cids_mapped_after_spread": int((rows >= 0).sum()),
    }
    del by_smiles, keys
    sid = tp.row_sums(rows, cid_counts("sid", "CID-SID.gz", work, args.limit_lines), n_rows)
    pmid = tp.row_sums(rows, cid_counts("pmid", "CID-PMID.gz", work, args.limit_lines), n_rows)
    pop = tp.term(sid, pmid)
    np.save(args.out / "tier_sid.npy", np.minimum(sid, np.iinfo(np.uint32).max).astype(np.uint32))
    np.save(args.out / "tier_pmid.npy", np.minimum(pmid, np.iinfo(np.uint32).max).astype(np.uint32))
    np.save(args.out / "tier_pop.npy", pop)
    stats.update({
        "share_rows_matched": round(stats["rows_matched_by_smiles"] / n_rows, 4),
        "share_rows_with_substance": round(float((sid > 0).mean()), 4),
        "share_rows_with_article": round(float((pmid > 0).mean()), 4),
        "pop_quantiles": {q: round(float(np.quantile(pop.astype(np.float32), q)), 3) for q in (0.5, 0.9, 0.99, 0.999)},
    })
    (args.out / "tier_popularity.json").write_text(json.dumps(stats, indent=2))
    log(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
