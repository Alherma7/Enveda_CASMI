"""Which of our molecules are in PubChem? Streams PubChem's CID-InChI-Key.gz once.

Reads `CID<TAB>InChI<TAB>InChIKey` lines and keeps only the InChIKey14 (first block, the same key the
competition scores on) of molecules we care about: every structure in train.parquet, in COCONUT and in
the CASMI 2017 solutions. Nothing is unpacked to disk; the output is small
(`data/processed/pubchem_membership.parquet`: inchikey14, n_cids, n_cids = number of PubChem CIDs, i.e.
stereo/isotope variants, sharing that 2D skeleton).

Usage: python scripts/pubchem_membership.py C:/path/CID-InChI-Key.gz
"""
import gzip
import hashlib
import io
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "processed" / "pubchem_membership.parquet"
EXPECTED_MD5 = "a89dcdd8d7b10d909977772988a0c931"  # from ftp.ncbi.nlm.nih.gov/.../CID-InChI-Key.gz.md5


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def md5_of(path, chunk=64 * 1024 * 1024):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def wanted_keys():
    keys = set(pq.read_table(ROOT / "data/raw/train.parquet", columns=["inchikey14"]).column(0).unique().to_pylist())
    n_train = len(keys)
    coco = pd.read_csv(ROOT / "data/raw/coconut/coconut_csv_lite-09-2026.csv", usecols=["standard_inchi_key"])
    keys |= set(coco["standard_inchi_key"].dropna().str[:14])
    n_coco_union = len(keys)
    casmi = pd.read_csv(ROOT / "data/external/casmi2017/CASMI-solutions.csv")
    keys |= set(casmi["InChIkey"].str[:14])
    log(f"claves objetivo: train {n_train:,} | + COCONUT {n_coco_union:,} | + CASMI 2017 {len(keys):,}")
    return keys


def main(gz_path):
    gz_path = Path(gz_path)
    size = gz_path.stat().st_size
    log(f"fichero: {gz_path} ({size / 1e9:.2f} GB)")
    got = md5_of(gz_path)
    log(f"md5 calculado: {got} | oficial: {EXPECTED_MD5} | {'COINCIDE' if got == EXPECTED_MD5 else 'DIFIERE -> fichero corrupto o incompleto'}")
    if got != EXPECTED_MD5:
        sys.exit(2)

    wanted = {k.encode() for k in wanted_keys()}
    counts, n, malformed, t0 = Counter(), 0, 0, time.time()
    with gzip.open(gz_path, "rb") as raw:
        f = io.BufferedReader(raw, buffer_size=32 * 1024 * 1024)
        for line in f:
            n += 1
            key = line.rstrip(b"\r\n").rsplit(b"\t", 1)[-1]
            if len(key) != 27 or key[14:15] != b"-":
                malformed += 1
                continue
            k14 = key[:14]
            if k14 in wanted:
                counts[k14] += 1
            if n % 10_000_000 == 0:
                log(f"{n / 1e6:,.0f} M líneas | coincidencias hasta ahora: {len(counts):,} | {n / (time.time() - t0) / 1e6:.2f} M líneas/s")
    log(f"terminado: {n:,} líneas; malformadas {malformed:,}; moléculas objetivo con alguna CID en PubChem: {len(counts):,} de {len(wanted):,}")
    df = pd.DataFrame({"inchikey14": [k.decode() for k in counts], "n_cids": list(counts.values())})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT)
    log(f"guardado: {OUT} ({len(df):,} filas)")


if __name__ == "__main__":
    main(sys.argv[1])
