"""How many candidate structures fall in a +-10 ppm mass window, using ALL of PubChem (+ COCONUT)?

Merges PubChem's `CID-Mass.gz` (CID, formula, monoisotopic mass, exact mass) with `CID-InChI-Key.gz`
(CID, InChI, InChIKey) by CID, in one streaming pass, so that candidates can be counted per 2D structure
(first InChIKey block, `inchikey14`) instead of per CID (each stereoisomer/isotopologue is its own CID).

Memory-light on purpose: every PubChem CID becomes ONE uint64 = (float32 mass bits << 32) | low32, where
low32 = (coconut_only_flag << 31) | (crc32(inchikey14) & 0x7FFFFFFF). Positive float32 bit patterns sort like
the numbers, so sorting the uint64s sorts by mass; ~1 GB for ~125 M CIDs. float32 keeps ~0.06 ppm precision at
350 Da, negligible against a 10 ppm window.

Queries: every molecule of the 5-library natural-product cohort (riken, gnps, massbank, mona, msdial), using the
mass of its formula (same as EDA section 8.3), with its tier under the competition's pool (PubChem or COCONUT).
Output: data/processed/pubchem_window_sizes.parquet (one row per query molecule).

Usage: python scripts/pubchem_candidate_windows.py CID-Mass.gz CID-InChI-Key.gz
"""
import gzip
import io
import re
import struct
import sys
import time
import zlib
from array import array
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "processed" / "pubchem_window_sizes.parquet"
NP_LIBS = ["riken", "gnps", "massbank", "mona", "msdial"]
PPM = 10.0
MONO = {
    "H": 1.00782503207, "C": 12.0, "N": 14.0030740048, "O": 15.9949146196, "F": 18.99840322, "Na": 22.9897692809,
    "Mg": 23.9850417, "Al": 26.98153863, "Si": 27.9769265325, "P": 30.97376163, "S": 31.972071, "Cl": 34.96885268,
    "K": 38.96370668, "Ca": 39.96259098, "Fe": 55.9349375, "Cu": 62.9295975, "Zn": 63.9291422, "As": 74.9215965,
    "Se": 79.9165213, "Br": 78.9183371, "I": 126.904473, "B": 11.0093054, "Li": 7.016004, "Pt": 194.9647917,
    "Sn": 119.9021947, "Co": 58.933195, "Mn": 54.938045, "Ni": 57.9353429, "Hg": 201.970643, "Cd": 113.9033585,
    "Pb": 207.9766521, "Ag": 106.905097, "Au": 196.966569, "Ti": 47.9479463, "Cr": 51.9405075, "Mo": 97.9054082,
    "Ba": 137.9052472, "Ge": 73.9211778, "Sb": 120.9038157, "Te": 129.9062244, "Bi": 208.9803987,
}
_F32 = struct.Struct("<f")
_U32 = struct.Struct("<I")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def k14_hash(key14: bytes) -> int:
    return zlib.crc32(key14) & 0x7FFFFFFF


def mass_bits(mass: float) -> int:
    return _U32.unpack(_F32.pack(mass))[0]


def pack(mass: float, low: int) -> int:
    return (mass_bits(mass) << 32) | low


def _rows(path, min_cols):
    with gzip.open(path, "rb") as raw:
        for line in io.BufferedReader(raw, buffer_size=32 * 1024 * 1024):
            p = line.rstrip(b"\r\n").split(b"\t")
            if len(p) >= min_cols:
                try:
                    yield int(p[0]), p
                except ValueError:
                    continue


def build_index(mass_gz, key_gz, extra):
    """Merge-join the two CID-sorted streams; `extra` = [(mass, key14_bytes)] COCONUT-only structures."""
    packed = array("Q")
    n_mass = n_join = 0
    t0 = time.time()
    it_m, it_k = _rows(mass_gz, 3), _rows(key_gz, 3)
    m = next(it_m, None)
    k = next(it_k, None)
    last_m = last_k = -1
    while m is not None and k is not None:
        cm, ck = m[0], k[0]
        if cm < last_m or ck < last_k:
            raise SystemExit("los ficheros no están ordenados por CID; el cruce por fusión no es válido")
        last_m, last_k = cm, ck
        if cm == ck:
            key = k[1][2]
            if len(key) == 27 and key[14:15] == b"-":
                try:
                    mass = float(m[1][2])
                except ValueError:
                    mass = None
                if mass is not None and mass > 0:
                    packed.append(pack(mass, k14_hash(key[:14])))
                    n_join += 1
            m, k = next(it_m, None), next(it_k, None)
            n_mass += 1
            if n_mass % 10_000_000 == 0:
                log(f"{n_mass / 1e6:,.0f} M CIDs cruzados | {n_mass / (time.time() - t0) / 1e6:.2f} M/s")
        elif cm < ck:
            m = next(it_m, None)
        else:
            k = next(it_k, None)
    log(f"cruce terminado: {n_mass:,} CIDs en ambos ficheros; {n_join:,} con masa e InChIKey válidos")
    for mass, key14 in extra:
        packed.append(pack(mass, (1 << 31) | k14_hash(key14)))
    arr = np.frombuffer(packed, dtype=np.uint64)
    log(f"ordenando {len(arr):,} entradas por masa (en el sitio)...")
    arr.sort()
    return arr, packed  # keep `packed` alive: `arr` is a view over its buffer


def count_windows(arr, masses, key_hashes, ppm=PPM):
    """Per query: unique 2D structures inside +-ppm, excluding the query itself. -> (n_pubchem, n_union)."""
    m32 = masses.astype(np.float32)
    lo_m = (masses * (1 - ppm * 1e-6)).astype(np.float32)
    hi_m = (masses * (1 + ppm * 1e-6)).astype(np.float32)
    lo_b = lo_m.view(np.uint32).astype(np.uint64) << np.uint64(32)
    hi_b = (hi_m.view(np.uint32).astype(np.uint64) << np.uint64(32)) | np.uint64(0xFFFFFFFF)
    lo = np.searchsorted(arr, lo_b, side="left")
    hi = np.searchsorted(arr, hi_b, side="right")
    n_pc, n_un = np.zeros(len(masses), dtype=np.int64), np.zeros(len(masses), dtype=np.int64)
    low_mask = np.uint64(0xFFFFFFFF)
    for i in range(len(masses)):
        low = (arr[lo[i]:hi[i]] & low_mask).astype(np.uint32)
        self_h = np.uint32(key_hashes[i])
        pc = np.unique(low[(low >> np.uint32(31)) == 0])
        co = np.unique(low[(low >> np.uint32(31)) == 1])
        n_pc[i] = len(pc) - (1 if (pc == self_h).any() else 0)
        n_un[i] = n_pc[i] + len(co)
    return n_pc, n_un


def formula_mass(f):
    c = Counter()
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        c[el] += int(n) if n else 1
    if any(el not in MONO for el in c):
        return np.nan
    return sum(MONO[el] * n for el, n in c.items())


def queries_and_pool():
    tr = pq.read_table(ROOT / "data/raw/train.parquet", columns=["inchikey14", "ingest_lib", "molecular_formula"]).to_pandas()
    tr["ingest_lib"] = tr["ingest_lib"].astype(str)
    n_libs = tr.groupby("inchikey14")["ingest_lib"].nunique()
    first = tr.drop_duplicates("inchikey14")[["inchikey14", "molecular_formula"]].set_index("inchikey14")
    libs_np = tr[tr["ingest_lib"].isin(NP_LIBS)].groupby("inchikey14")["ingest_lib"].agg(lambda s: sorted(set(s)))
    q = first.loc[libs_np.index].copy()
    q["n_libs"] = n_libs.reindex(q.index)
    q["libs_np"] = libs_np.map(",".join)
    q = q[~q["molecular_formula"].str.contains(r"[+-]")]
    uf = {f: formula_mass(f) for f in q["molecular_formula"].unique()}
    q["mass"] = q["molecular_formula"].map(uf)
    q = q[q["mass"].notna()].reset_index()

    coco = pd.read_csv(ROOT / "data/raw/coconut/coconut_csv_lite-09-2026.csv", usecols=["standard_inchi_key", "exact_molecular_weight"])
    coco["inchikey14"] = coco["standard_inchi_key"].astype(str).str[:14]
    coco = coco.dropna(subset=["exact_molecular_weight"]).drop_duplicates("inchikey14")
    pc_keys = set(pd.read_parquet(ROOT / "data/processed/pubchem_membership.parquet")["inchikey14"])
    extra_df = coco[~coco["inchikey14"].isin(pc_keys)]
    extra = [(float(m), k.encode()) for k, m in zip(extra_df["inchikey14"], extra_df["exact_molecular_weight"])]
    coco_keys = set(coco["inchikey14"])
    q["en_pubchem"] = q["inchikey14"].isin(pc_keys)
    q["en_coconut"] = q["inchikey14"].isin(coco_keys)
    q["tier"] = np.select([q["n_libs"] > 1, q["en_pubchem"] | q["en_coconut"]], ["tier 1", "tier 2"], default="tier 3")
    log(f"consultas: {len(q):,} moléculas de la cohorte de 5 librerías | COCONUT fuera de PubChem: {len(extra):,}")
    return q, extra


def main(mass_gz, key_gz):
    q, extra = queries_and_pool()
    arr, _keep = build_index(mass_gz, key_gz, extra)
    log("contando vecinas por ventana de +-10 ppm...")
    hashes = np.array([k14_hash(k.encode()) for k in q["inchikey14"]], dtype=np.uint32)
    q["n_pubchem"], q["n_union"] = count_windows(arr, q["mass"].to_numpy(dtype=np.float64), hashes)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    q.to_parquet(OUT)
    log(f"guardado: {OUT} ({len(q):,} filas)")
    print(q.groupby("tier")[["n_pubchem", "n_union"]].median())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
