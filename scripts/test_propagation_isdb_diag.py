"""Diagnosis of the one ISDB difference step 0a could not explain by a tie at the 256-peak cut (tuning class 2,
AWFZJSUJFSUBQU, draw 4, worst candidate YZANFWDKMDESHV: stored 0.065677, Mac 0.065074). First run (2026-10-28): no
tie, no duplicated m/z, stable argsorts change nothing. This run separates the three remaining suspects:

1. entropy threshold: `clean_spectrum` reweights a spectrum whose entropy is < 3.0; one near 3.0 can flip by rounding;
2. tolerance edge: a query/library peak pair at |delta m/z| ~ 0.01 Da can match or not;
3. different data: the Mac's train.parquet (downloaded after 2026-10-15) may not be the one the tables were built
   from (Windows); checked on every tuning class-2 group with `target_mass`, stored in the table and recomputed here
   as the median neutral mass of the rebuilt query spectra (the builder's definition).

    python scripts/test_propagation_isdb_diag.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import config, data, features, fpnet_data, similarity, simlib, spectra_store  # noqa: E402
from build_ranker_dataset import ISDB_LIBRARIES  # noqa: E402
from iceberg_ranker_posthoc import query_draws  # noqa: E402

MOLECULE, DRAW, CANDIDATE = "AWFZJSUJFSUBQU", 4, "YZANFWDKMDESHV"
TOL = 0.01


def raw_entropy(mz, it, prec):
    """Entropy of the probabilities `clean_spectrum` has just before its reweighting step."""
    mz, it = np.asarray(mz, dtype=np.float64), np.asarray(it, dtype=np.float64)
    it = it[mz <= prec + 2.0]
    it = it[it >= 0.002 * it.max()]
    it = np.sort(it)[-256:]
    p = it / it.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def main():
    meta = data.load_metadata(config.TRAIN_PARQUET)
    present = set(meta["inchikey14"])
    keys = [k for k in fpnet_data.load_cohorts()["tuning"] if k in present]
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
    queries = query_draws(meta, keys, "tuning", False, counts)
    rows = queries[(MOLECULE, DRAW)]

    isdb = simlib.load(ISDB_LIBRARIES)
    print(f"train.parquet: {config.TRAIN_PARQUET.stat().st_size:,} bytes")
    for lib in isdb.libraries:
        r = lib.row_of.get(CANDIDATE)
        if r is None:
            continue
        a, b = lib.store.offsets[r], lib.store.offsets[r + 1]
        lib_mz, lib_p = lib.store.mz[a:b], lib.store.probs[a:b]
        print(f"library polarity {lib.polarity:+.0f}: candidate spectrum with {b - a} peaks")
        for _, row in rows.iterrows():
            if spectra_store.polarity(row.get("ionization_mode"), row["adduct"]) != lib.polarity:
                continue
            q = simlib.clean(row["ms2_mzs"], row["ms2_normalized_intensities"], row["precursor_mz"])
            if not len(q[0]):
                continue
            sim = float(lib.max_similarities([CANDIDATE], [q])[0]) if hasattr(lib, "max_similarities") else np.nan
            gaps = np.abs(np.abs(q[0][:, None] - lib_mz[None, :]) - TOL).min() if len(lib_mz) else np.nan
            ent = raw_entropy(row["ms2_mzs"], row["ms2_normalized_intensities"], row["precursor_mz"])
            py = similarity.entropy_similarity(q[0], q[1], lib_mz, lib_p, tolerance=TOL)
            print(f"  {row['adduct']:10s} sim {sim:.6f} (pure Python {py:.6f})  entropy before reweight {ent:.12f} (3.0 - it = {3.0 - ent:+.2e})"
                  f"  closest |delta m/z| to the 0.01 edge {gaps:.2e}")

    table = pd.read_parquet(config.DATA_PROCESSED_DIR / "ranker_gfi" / "tuning.parquet",
                            columns=["molecule", "draw", "target_mass"])
    stored = table.groupby(["molecule", "draw"])["target_mass"].first()
    again = {}
    for (m, d) in stored.index:
        g = queries[(m, int(d))]
        mass = features.neutral_mass(g["precursor_mz"].to_numpy(), g["adduct"].to_numpy())
        again[(m, d)] = float(np.median(mass[~np.isnan(mass)]))
    # the tables store target_mass as float32 (rounding up to ~6e-5 Da at these masses): compare after the same rounding
    again32 = pd.Series(again).reindex(stored.index).to_numpy(np.float32)
    stored32 = stored.to_numpy(np.float32)
    differ = again32 != stored32
    print(f"target_mass (float32), tuning class-2 groups with rows: {len(stored32)}; not identical: {differ.sum()}; "
          f"max difference {np.abs(again32.astype(np.float64) - stored32).max():.2e} Da")


if __name__ == "__main__":
    main()
