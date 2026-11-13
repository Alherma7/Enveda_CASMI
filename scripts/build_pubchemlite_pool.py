"""Every PubChemLite structure as extra pool rows (sheet docs/research/2026-11-13-pubchemlite-pool-sheet.md, step 0.2).

Unlike scripts/pubchem_reopen_build.py (2026-10-02: only report A's windows), this covers the whole of PubChemLite,
described exactly as the pool (`poolbuild.describe_structure`, RDKit) and deduplicated:
- plain key: RDKit InChIKey first block not already in the pool, first occurrence kept;
- metric key (`evaluate.canonicalize_to_inchikey14`, the competition's tautomer-canonical identity): not equal to the
  metric key of a pool structure within +-8.5 ppm, nor of an earlier kept PubChemLite structure. Metric twins share
  formula and mass, so only pool rows near some new mass need a metric key.
Fingerprints: Morgan-2048 (from `describe_structure`, as the pool) and FPNet bits (the selection stored in the shipped
checkpoints, checked on 200 random pool rows against data/processed/pool/fp_fpnet.npy).

Resumable: each stage writes a file under the output directory and is skipped when it exists.

    python scripts/build_pubchemlite_pool.py [--limit N]   # --limit: smoke test on the first N PubChemLite rows

Writes data/processed/pubchemlite_pool/{extra_pool.parquet, extra_morgan.npy, extra_fpnet.npy, pcl_keys.parquet,
build_report.json}. pcl_keys.parquet = every RDKit key of PubChemLite, pool keys included (the benefit cohort needs
"in PubChemLite" for structures that are already pool rows from train).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config, evaluate, fingerprints, fpnet, poolbuild, pubchemlite  # noqa: E402
from src import pool as pool_mod  # noqa: E402

PCL = ROOT / "data" / "external" / "pubchem" / "PubChemLite_exposomics_20260925.csv"
PCL_MD5 = "3023e89b20e5b57bd3e2c70dc1366be1"
CHECKPOINTS = [ROOT / "models" / "fpnet" / name / "best.pt" for name in ("s_ctr_aug", "m_ctr_aug")]
OUT_DIR = config.DATA_PROCESSED_DIR / "pubchemlite_pool"
PPM = 8.5
DESC_KEYS = ("inchikey14", "smiles", "neutral_mass", "charged", "multi_fragment")


def fpnet_packed(args):
    smiles, bits = args
    dense = fingerprints.full_fingerprint(smiles)
    if dense is None:
        return np.zeros((len(bits) + 7) // 8, dtype=np.uint8)
    return np.packbits(dense[bits])


def checkpoint_bits() -> np.ndarray:
    selections = [fpnet.load_checkpoint(path, "cpu")[1] for path in CHECKPOINTS]
    if any(b is None for b in selections) or not all(np.array_equal(selections[0], b) for b in selections[1:]):
        raise SystemExit("the shipped FPNet checkpoints do not carry one common bit selection")
    return selections[0]


def first_kept(metric_new: list, seen: set) -> np.ndarray:
    """True for each new structure whose metric key is not in `seen` (pool twins) nor an earlier new one; a structure
    without a metric key (canonicalisation failed) is kept. `seen` is updated in place."""
    keep = np.ones(len(metric_new), dtype=bool)
    for i, key in enumerate(metric_new):
        if not key:
            continue
        if key in seen:
            keep[i] = False
        else:
            seen.add(key)
    return keep


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stage_describe(pool, workers, report, limit, log) -> tuple[pd.DataFrame, np.ndarray]:
    frame_path, morgan_path = OUT_DIR / "stage1_described.parquet", OUT_DIR / "stage1_morgan.npy"
    stamp_path = OUT_DIR / "stage1_stamp.json"
    stamp = {"file": PCL.name, "md5": PCL_MD5, "limit": limit}
    if frame_path.exists() and morgan_path.exists():
        if not stamp_path.exists() or json.loads(stamp_path.read_text()) != stamp:
            raise SystemExit(f"stage 1 in {OUT_DIR} was built from another input or --limit; delete the directory")
        log("stage 1 on disk, skipped")
        return pd.read_parquet(frame_path), np.load(morgan_path)
    pcl = pubchemlite.read_pubchemlite(PCL)
    if limit:
        pcl = pcl.head(limit)
    report["pubchemlite_rows"] = len(pcl)
    desc = workers.map(poolbuild.describe_structure, pcl["smiles"].tolist(), chunksize=200)
    keep = [i for i, d in enumerate(desc) if d is not None]
    report["unparsable"] = len(desc) - len(keep)
    frame = pd.DataFrame([{k: desc[i][k] for k in DESC_KEYS} for i in keep])
    morgan = np.stack([desc[i]["fingerprint"] for i in keep])
    frame["pubchem_key"] = pcl["inchikey14"].to_numpy()[keep]
    report["rdkit_key_differs_from_pubchem"] = int((frame["inchikey14"] != frame["pubchem_key"]).sum())
    pd.DataFrame({"inchikey14": frame["inchikey14"].drop_duplicates()}).to_parquet(OUT_DIR / "pcl_keys.parquet")
    in_pool = frame["inchikey14"].isin(set(pool.inchikey14)).to_numpy()
    report["already_in_pool"] = int(in_pool.sum())
    ok = ~in_pool & ~frame["inchikey14"].duplicated().to_numpy()
    report["plain_key_duplicates"] = int((~in_pool).sum() - ok.sum())
    frame, morgan = frame[ok].reset_index(drop=True), morgan[ok]
    report["new_plain_key"] = len(frame)
    frame.to_parquet(frame_path)
    np.save(morgan_path, morgan)
    stamp_path.write_text(json.dumps(stamp))
    log(f"stage 1: {len(frame):,} new structures by plain key")
    return frame, morgan


def stage_metric(pool, frame, workers, report, log) -> tuple[list, list]:
    path = OUT_DIR / "stage2_metric.parquet"
    near = np.flatnonzero(pubchemlite.near_any(pool.neutral_mass, frame["neutral_mass"].to_numpy(), PPM))
    report["pool_rows_near_new_masses"] = len(near)
    if path.exists():
        log("stage 2 on disk, skipped")
        stored = pd.read_parquet(path)
        pool_part = stored[stored["side"] == "pool"]
        if not np.array_equal(pool_part["row"].to_numpy(), near):
            raise SystemExit("stage2_metric.parquet does not match the current pool / stage 1; delete it")
        return pool_part["metric_key"].tolist(), stored.loc[stored["side"] == "new", "metric_key"].tolist()
    t0 = time.time()
    pool_metric = workers.map(evaluate.canonicalize_to_inchikey14, pool.smiles[near].tolist(), chunksize=200)
    log(f"stage 2: metric keys of {len(near):,} pool rows ({time.time() - t0:.0f} s)")
    new_metric = workers.map(evaluate.canonicalize_to_inchikey14, frame["smiles"].tolist(), chunksize=200)
    log(f"stage 2: metric keys of {len(new_metric):,} new rows ({time.time() - t0:.0f} s)")
    pd.concat([pd.DataFrame({"side": "pool", "row": near, "metric_key": pool_metric}),
               pd.DataFrame({"side": "new", "row": np.arange(len(frame)), "metric_key": new_metric})],
              ignore_index=True).to_parquet(path)
    report["metric_seconds"] = round(time.time() - t0)
    return pool_metric, new_metric


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="smoke test: first N PubChemLite rows")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    global OUT_DIR
    if args.out is not None:
        OUT_DIR = args.out
    elif args.limit:
        OUT_DIR = OUT_DIR.with_name(OUT_DIR.name + "_smoke")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)  # noqa: E731
    report_path = OUT_DIR / "build_report.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    report.update({"pubchemlite_file": PCL.name, "pubchemlite_md5": PCL_MD5, "limit": args.limit})

    if md5(PCL) != PCL_MD5:
        raise SystemExit(f"{PCL.name}: md5 differs from the Zenodo record ({PCL_MD5})")
    log("PubChemLite md5 verified")
    pool = pool_mod.load_pool()
    bits = checkpoint_bits()
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as workers:
        frame, morgan = stage_describe(pool, workers, report, args.limit, log)
        report_path.write_text(json.dumps(report, indent=2))
        pool_metric, new_metric = stage_metric(pool, frame, workers, report, log)
        keep = first_kept(new_metric, {k for k in pool_metric if k})
        report["dropped_metric_twins"] = int((~keep).sum())
        report["metric_key_failed"] = int(sum(1 for k in new_metric if not k))
        frame, morgan = frame[keep].reset_index(drop=True), morgan[keep]
        frame["metric_key"] = np.asarray(new_metric, dtype=object)[keep]

        rng = np.random.default_rng(config.RANDOM_STATE)
        check_rows = np.sort(rng.choice(len(pool.smiles), size=200, replace=False))
        recomputed = np.stack(workers.map(fpnet_packed, [(s, bits) for s in pool.smiles[check_rows]], chunksize=10))
        stored = np.asarray(pool_mod.load_fpnet_fingerprints()[check_rows])
        report["fpnet_check_rows_equal"] = int((recomputed == stored).all(axis=1).sum())
        report["fpnet_check_rows"] = len(check_rows)
        if report["fpnet_check_rows_equal"] != len(check_rows):
            report_path.write_text(json.dumps(report, indent=2))
            raise SystemExit("FPNet bits recomputed from the checkpoint selection differ from fp_fpnet.npy")
        log("FPNet bit check: 200/200 pool rows identical; computing bits of the new rows")
        fpnet_fp = np.stack(workers.map(fpnet_packed, [(s, bits) for s in frame["smiles"]], chunksize=200))

    order = np.argsort(frame["neutral_mass"].to_numpy(), kind="stable")
    frame = frame.iloc[order].reset_index(drop=True)
    frame["source"] = "pubchemlite"
    frame.to_parquet(OUT_DIR / "extra_pool.parquet")
    np.save(OUT_DIR / "extra_morgan.npy", np.ascontiguousarray(morgan[order]))
    np.save(OUT_DIR / "extra_fpnet.npy", np.ascontiguousarray(fpnet_fp[order]))
    report["extra_structures"] = len(frame)
    report["extra_charged"] = int(frame["charged"].sum())
    report["extra_multi_fragment"] = int(frame["multi_fragment"].sum())
    report["seconds_last_run"] = round(time.time() - t0)
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
