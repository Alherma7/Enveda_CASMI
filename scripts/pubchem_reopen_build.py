"""Extra candidates for the PubChemLite reopen (docs/research/2026-10-02-pubchem-reopen.md, pre-registered):
PubChemLite structures inside report A's +-8.5 ppm windows, described exactly as the pool (RDKit) and deduplicated.

Kept: RDKit neutral mass (largest fragment, `poolbuild.describe_structure`) within 8.5 ppm of a report-A target
mass (notebook 05's A2/A1 evidence, every draw); plain key not in the pool; metric tautomer key
(`evaluate.canonicalize_to_inchikey14`) not equal to that of a pool structure in those windows nor of an earlier
kept PubChemLite structure. Fingerprints: Morgan-2048 (pool) and FPNet bits (`fpnet/bits.npy`, checked against
`pool/fp_fpnet.npy` on random pool rows).

    python scripts/pubchem_reopen_build.py
Writes data/processed/pubchem_reopen/{extra_pool.parquet, extra_morgan.npy, extra_fpnet.npy, build_report.json}.
"""
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config, evaluate, fingerprints, fpnet_data, poolbuild, pubchemlite  # noqa: E402
from src import pool as pool_mod  # noqa: E402

PCL = ROOT / "data" / "external" / "pubchem" / "PubChemLite_exposomics_20260925.csv"
OUT_DIR = config.DATA_PROCESSED_DIR / "pubchem_reopen"
DIAG = config.DATA_PROCESSED_DIR / "diagnosis"
PPM = 8.5
PREFILTER_PPM = 12.0  # on PubChem's own mass, before RDKit; the exact 8.5 ppm cut uses the RDKit mass


def fpnet_packed(args):
    smiles, bits = args
    dense = fingerprints.full_fingerprint(smiles)
    if dense is None:
        return np.zeros((len(bits) + 7) // 8, dtype=np.uint8)
    return np.packbits(dense[bits])


def target_masses() -> np.ndarray:
    masses = []
    for tag in ("A2", "A1"):
        with open(DIAG / f"runs_{tag}.pkl", "rb") as fh:
            runs, _index = pickle.load(fh)
        masses += [ev.target_mass for run in runs for ev in run["evidence"].values()]
        del runs, _index
    masses = np.unique(np.asarray(masses, dtype=np.float64))
    return masses[~np.isnan(masses)]


def main():
    t0 = time.time()
    report = {}
    targets = target_masses()
    report["target_masses"] = len(targets)
    print(f"[{time.time() - t0:5.0f}s] {len(targets):,} distinct report-A target masses", flush=True)

    pool = pool_mod.load_pool()
    pcl = pubchemlite.read_pubchemlite(PCL)
    report["pubchemlite_rows"] = len(pcl)
    pcl = pcl[pubchemlite.near_any(pcl["mass"].to_numpy(), targets, PREFILTER_PPM)]
    report["prefilter_in_windows"] = len(pcl)
    pcl = pcl[~pcl["inchikey14"].isin(set(pool.inchikey14))]
    report["prefilter_not_in_pool"] = len(pcl)

    bits = np.load(fpnet_data.FPNET_DIR / "bits.npy").astype(np.int64)
    window_rows = np.unique(np.concatenate([pool_mod.window(pool, t, PPM) for t in targets]))
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as workers:
        desc = workers.map(poolbuild.describe_structure, pcl["smiles"].tolist(), chunksize=50)
        print(f"[{time.time() - t0:5.0f}s] described {len(desc):,} PubChemLite structures", flush=True)
        keep = [i for i, d in enumerate(desc) if d is not None]
        report["unparsable"] = len(desc) - len(keep)
        frame = pd.DataFrame([{k: desc[i][k] for k in ("inchikey14", "smiles", "neutral_mass", "charged", "multi_fragment")}
                              for i in keep])
        morgan = np.stack([desc[i]["fingerprint"] for i in keep])
        frame["pubchem_key"] = pcl["inchikey14"].to_numpy()[keep]
        report["rdkit_key_differs_from_pubchem"] = int((frame["inchikey14"] != frame["pubchem_key"]).sum())
        ok = (pubchemlite.near_any(frame["neutral_mass"].to_numpy(), targets, PPM)
              & ~frame["inchikey14"].isin(set(pool.inchikey14)).to_numpy()
              & ~frame["inchikey14"].duplicated().to_numpy())
        frame, morgan = frame[ok].reset_index(drop=True), morgan[ok]
        report["in_windows_new_plain_key"] = len(frame)

        pool_metric = workers.map(evaluate.canonicalize_to_inchikey14, pool.smiles[window_rows].tolist(), chunksize=50)
        new_metric = workers.map(evaluate.canonicalize_to_inchikey14, frame["smiles"].tolist(), chunksize=50)
        print(f"[{time.time() - t0:5.0f}s] metric keys: {len(pool_metric):,} pool window rows, {len(new_metric):,} new", flush=True)
        seen = {k for k in pool_metric if k}
        report["pool_window_rows"] = len(window_rows)
        keep_metric = []
        for key in new_metric:
            keep_metric.append(key is None or key not in seen)
            if key:
                seen.add(key)
        keep_metric = np.asarray(keep_metric, dtype=bool)
        report["dropped_tautomer_duplicates"] = int((~keep_metric).sum())
        frame, morgan = frame[keep_metric].reset_index(drop=True), morgan[keep_metric]
        frame["metric_key"] = np.asarray(new_metric, dtype=object)[keep_metric]

        rng = np.random.default_rng(config.RANDOM_STATE)
        check_rows = np.sort(rng.choice(len(pool.smiles), size=200, replace=False))
        recomputed = np.stack(workers.map(fpnet_packed, [(s, bits) for s in pool.smiles[check_rows]], chunksize=10))
        stored = np.asarray(pool_mod.load_fpnet_fingerprints()[check_rows])
        report["fpnet_check_rows_equal"] = int((recomputed == stored).all(axis=1).sum())
        report["fpnet_check_rows"] = len(check_rows)
        fpnet_fp = np.stack(workers.map(fpnet_packed, [(s, bits) for s in frame["smiles"]], chunksize=50))

    order = np.argsort(frame["neutral_mass"].to_numpy(), kind="stable")
    frame = frame.iloc[order].reset_index(drop=True)
    frame["source"] = "pubchemlite"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OUT_DIR / "extra_pool.parquet")
    np.save(OUT_DIR / "extra_morgan.npy", np.ascontiguousarray(morgan[order]))
    np.save(OUT_DIR / "extra_fpnet.npy", np.ascontiguousarray(fpnet_fp[order]))
    report["extra_structures"] = len(frame)
    report["seconds"] = round(time.time() - t0)
    (OUT_DIR / "build_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
