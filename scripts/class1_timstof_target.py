"""Test-like Class-1 target distribution of the truth's library score (2026-09-29).

The test is timsTOF; its Class-1 molecules have public reference spectra from OTHER instruments. Here:
enveda-180 (timsTOF) query spectra of the 2,288 structures that also have non-timsTOF spectra, scored
by Channel 1 against those non-timsTOF spectra only; test spectra-per-molecule counts, 5 draws. No
FPNet is involved (the library score is spectral similarity only), so FPNet's training set does not
matter here, and report A is not used. Output: data/processed/ranker_c1/timstof_truth_lib.parquet,
the target for `scripts/train_ranker_c1w.py`'s Class-1 weights.

    python scripts/class1_timstof_target.py        # ~1 min
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import candidates, channel1, class2eval, config, data  # noqa: E402

COLS = ["inchikey14", "precursor_mz", "adduct", "instrument_type", "ionization_mode", "collision_energy_ev",
        "ms2_mzs", "ms2_normalized_intensities"]
OUT = config.DATA_PROCESSED_DIR / "ranker_c1" / "timstof_truth_lib.parquet"


def main():
    t0 = time.time()
    meta = data.load_metadata(config.TRAIN_PARQUET, columns=[*data.METADATA_COLUMNS, "instrument_type"])
    tims = meta["instrument_type"].fillna("").str.lower().str.contains("tims").to_numpy()
    both = set(meta.loc[tims, "inchikey14"]) & set(meta.loc[~tims, "inchikey14"])
    e180 = (meta["ingest_lib"] == "enveda-180").to_numpy()
    query_pool = meta.index[tims & e180 & meta["inchikey14"].isin(both).to_numpy()]
    ref_rows = meta.index[~tims & meta["inchikey14"].isin(both).to_numpy()]
    print(f"molecules {meta.loc[query_pool, 'inchikey14'].nunique()}, query rows {len(query_pool)}, "
          f"ref rows {len(ref_rows)}", flush=True)
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
    library = candidates.build_reference_library(
        data.load_rows_by_position(config.TRAIN_PARQUET, ref_rows, columns=COLS), entropy_weight=True)
    qall = data.load_rows_by_position(config.TRAIN_PARQUET, query_pool, columns=COLS)
    qall["molecule_id"] = qall["inchikey14"]
    out = []
    for d in range(5):
        q = qall.loc[class2eval.sample_query_rows(meta, query_pool, counts, seed=d)]
        pred = channel1.predict_channel1(q, library, ppm_window=8.5, entropy_weight=True)
        for mid, n in q["molecule_id"].value_counts().items():
            out.append({"molecule": mid, "draw": d, "truth_lib": float(dict(pred.get(mid, [])).get(mid, 0.0)),
                        "n_spectra": int(n)})
        print(f"draw {d} {time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(out)
    res.to_parquet(OUT, index=False)
    t = res["truth_lib"]
    print("realized spectra/molecule", round(res["n_spectra"].mean(), 2), "target", round(counts.mean(), 2))
    print("quantiles .1/.25/.5/.75/.9", np.round(t.quantile([.1, .25, .5, .75, .9]).to_numpy(), 3).tolist())
    print(">=0.95", round((t >= .95).mean(), 3), "0.3-0.8", round(((t >= .3) & (t < .8)).mean(), 3),
          "==0", round((t == 0).mean(), 3), ">=0.8 (gated)", round((t >= .8).mean(), 3))
    print("written", OUT)


if __name__ == "__main__":
    main()
