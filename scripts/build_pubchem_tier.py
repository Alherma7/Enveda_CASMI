"""PubChem tier for the PubChem-only channel (docs/research/2026-10-03-reach-experiment-sheet.md): every PubChem
2D structure that is NOT in our candidate pool, sorted by monoisotopic mass, as three flat files a Kaggle kernel
can memory-map:

    pc_mass.npy    float64 (n,)      PubChem monoisotopic mass, ascending
    pc_off.npy     uint64  (n + 1,)  byte offsets into pc_smiles.bin
    pc_smiles.bin  bytes             the SMILES, concatenated

Inputs (PubChem FTP, Compound/Extras; public domain): CID-Mass.gz (CID, formula, monoisotopic mass, exact mass),
CID-InChI-Key.gz (CID, InChI, InChIKey), CID-SMILES.gz (CID, SMILES). All three are sorted by CID and merged in one
streaming pass. Kept: mass in [MASS_LO, MASS_HI], formula made only of ELEMENTS and containing carbon, no charge,
a single fragment; one row per InChIKey first block (the lowest CID), and none whose first block is a pool key.

Two stages, resumable: (1) stream -> data/external/pubchem/tier_buckets/<10 Da>.tsv (skipped when the DONE marker
exists); (2) per bucket: de-duplicate by first block, sort by mass, append to the three files.

    python scripts/build_pubchem_tier.py CID-Mass.gz CID-InChI-Key.gz CID-SMILES.gz [--limit N_CIDS]
"""
import argparse
import gzip
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import pool as pool_mod  # noqa: E402

OUT = ROOT / "data" / "external" / "pubchem" / "tier"
BUCKETS = ROOT / "data" / "external" / "pubchem" / "tier_buckets"
MASS_LO, MASS_HI, BUCKET_DA = 80.0, 2000.0, 10.0
ELEMENTS = {"C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I"}
_ELEMENT = re.compile(r"[A-Z][a-z]?")
FLUSH_ROWS = 200_000


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def formula_ok(formula: str) -> bool:
    """Only ELEMENTS, with carbon, uncharged (PubChem writes charges as a trailing +, -, +2 ...)."""
    if not formula or "+" in formula or "-" in formula:
        return False
    found = set(_ELEMENT.findall(formula))
    return "C" in found and found <= ELEMENTS


def rows_of(path):
    """(cid, fields after the CID) per line of a CID-sorted, tab-separated .gz."""
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            cid, _, rest = line.rstrip("\n").partition("\t")
            yield int(cid), rest


def advance(stream, cid):
    """The fields of `cid` in a CID-sorted stream, or None when it is missing (the stream stays just past it)."""
    for other, rest in stream:
        if other == cid:
            return rest
        if other > cid:
            stream.send_back = (other, rest)
            return None
    return None


class Peekable:
    """A CID-sorted stream that can give back one row read too far."""

    def __init__(self, rows):
        self.rows, self.send_back = rows, None

    def __iter__(self):
        return self

    def __next__(self):
        if self.send_back is not None:
            row, self.send_back = self.send_back, None
            return row
        return next(self.rows)


def stage_buckets(mass_path, key_path, smiles_path, pool_keys, limit=None):
    BUCKETS.mkdir(parents=True, exist_ok=True)
    buffers, counts, t0 = {}, dict(read=0, mass=0, formula=0, in_pool=0, fragment=0, missing=0, kept=0), time.time()
    keys, smiles = Peekable(rows_of(key_path)), Peekable(rows_of(smiles_path))

    def flush(bucket=None):
        for b in ([bucket] if bucket is not None else list(buffers)):
            with open(BUCKETS / f"{b:04d}.tsv", "a", encoding="utf-8") as fh:
                fh.writelines(buffers.pop(b))

    n_buffered = 0
    for cid, rest in rows_of(mass_path):
        counts["read"] += 1
        if limit and counts["read"] > limit:
            break
        if counts["read"] % 5_000_000 == 0:
            log(f"{counts}  ({time.time() - t0:.0f}s)")
        formula, mono, _ = rest.split("\t")
        mass = float(mono)
        if not MASS_LO <= mass <= MASS_HI:
            counts["mass"] += 1
            continue
        if not formula_ok(formula):
            counts["formula"] += 1
            continue
        key_fields, smi = advance(keys, cid), advance(smiles, cid)
        if key_fields is None or smi is None:
            counts["missing"] += 1
            continue
        key14 = key_fields.rsplit("\t", 1)[-1][:14]
        if key14 in pool_keys:
            counts["in_pool"] += 1
            continue
        if "." in smi:
            counts["fragment"] += 1
            continue
        counts["kept"] += 1
        bucket = int(mass // BUCKET_DA)
        buffers.setdefault(bucket, []).append(f"{mono}\t{key14}\t{smi}\n")
        n_buffered += 1
        if n_buffered >= FLUSH_ROWS * 10:
            flush()
            n_buffered = 0
    flush()
    (BUCKETS / "DONE").write_text(str(counts))
    log(f"stage 1 done: {counts}")


def stage_tier():
    OUT.mkdir(parents=True, exist_ok=True)
    masses, lengths, n_dup = [], [], 0
    with open(OUT / "pc_smiles.bin", "wb") as blob:
        for path in sorted(BUCKETS.glob("*.tsv")):
            frame = pd.read_csv(path, sep="\t", header=None, names=["mass", "key14", "smiles"], dtype={"mass": np.float64},
                                quoting=3, keep_default_na=False)
            n = len(frame)
            frame = frame.drop_duplicates("key14").sort_values("mass", kind="stable")
            n_dup += n - len(frame)
            encoded = [s.encode("ascii", "replace") for s in frame["smiles"]]
            blob.write(b"".join(encoded))
            masses.append(frame["mass"].to_numpy())
            lengths.append(np.fromiter((len(e) for e in encoded), dtype=np.uint64, count=len(encoded)))
    mass = np.concatenate(masses)
    assert np.all(np.diff(mass) >= 0), "tier not mass-sorted"
    off = np.concatenate([[0], np.cumsum(np.concatenate(lengths))]).astype(np.uint64)
    np.save(OUT / "pc_mass.npy", mass)
    np.save(OUT / "pc_off.npy", off)
    log(f"tier: {len(mass):,} structures ({n_dup:,} duplicate first blocks dropped), {off[-1] / 1e9:.2f} GB of SMILES -> {OUT}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mass"), parser.add_argument("keys"), parser.add_argument("smiles")
    parser.add_argument("--limit", type=int, default=None, help="CIDs to read (smoke test only)")
    args = parser.parse_args()
    if not (BUCKETS / "DONE").exists():
        for stale in BUCKETS.glob("*.tsv"):  # a stage-1 run that died half-way appended partial buckets
            stale.unlink()
        pool_keys = set(pool_mod.load_pool().inchikey14)
        log(f"pool keys: {len(pool_keys):,}")
        stage_buckets(args.mass, args.keys, args.smiles, pool_keys, args.limit)
    stage_tier()


if __name__ == "__main__":
    main()
