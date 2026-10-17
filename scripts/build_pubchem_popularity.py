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
import http.client
import io
import sys
import time
import urllib.request
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FTP = "https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/"
COUNTS = {"sid": "CID-SID.gz", "pmid": "CID-PMID.gz", "patent": "CID-Patent.gz"}
CHUNK = 5_000_000


class ResumableGunzip(io.RawIOBase):
    """The decompressed bytes of a remote .gz file. A dropped connection is reopened with an HTTP Range request at
    the next compressed byte and fed to the same decompressor, so nothing is read twice or lost."""

    def __init__(self, url: str, retries: int = 20):
        self.url, self.retries, self.offset = url, retries, 0
        self.inflate = zlib.decompressobj(16 + zlib.MAX_WBITS)
        self.pending, self.response, self.eof = b"", None, False

    def _raw(self, size: int) -> bytes:
        for attempt in range(self.retries + 1):
            try:
                if self.response is None:
                    request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.offset}-"})
                    self.response = urllib.request.urlopen(request, timeout=300)
                data = self.response.read(size)
                self.offset += len(data)
                return data
            except (OSError, http.client.HTTPException) as error:
                self.response = None
                if attempt == self.retries:
                    raise
                print(f"  connection lost at byte {self.offset:,} ({error!r}); retry {attempt + 1}", flush=True)
                time.sleep(min(60, 5 * (attempt + 1)))
        return b""

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        while not self.pending and not self.eof:
            raw = self._raw(1 << 20)
            if not raw:
                self.pending, self.eof = self.inflate.flush(), True
                break
            self.pending = self.inflate.decompress(raw)
            while self.inflate.unused_data:  # a multi-member .gz: the next member starts here
                rest = self.inflate.unused_data
                self.inflate = zlib.decompressobj(16 + zlib.MAX_WBITS)
                self.pending += self.inflate.decompress(rest)
        n = min(len(buffer), len(self.pending))
        buffer[:n], self.pending = self.pending[:n], self.pending[n:]
        return n


def stream(name: str, usecols, limit: int | None):
    """Chunks of the tab-separated file `name` read straight from the FTP over HTTPS."""
    handle = io.BufferedReader(ResumableGunzip(FTP + name), buffer_size=1 << 20)
    reader = pd.read_csv(handle, sep="\t", header=None, usecols=usecols, chunksize=CHUNK, dtype=str,
                         quoting=3, nrows=limit, on_bad_lines="skip", engine="c")
    yield from reader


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
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pool_keys = pd.read_parquet(ROOT / "data/processed/pool/pool.parquet", columns=["inchikey14"])["inchikey14"]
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
