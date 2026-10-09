"""ICEBERG simulated spectra -> FPNet extra training rows (sheet docs/research/2026-10-05-fpnet-simulated-training-sheet.md,
arm T "as in the test"). Reads the per-energy spectra simulated on 2026-10-05
(data/processed/iceberg/kaggle_out/iceberg_spectra_*.parquet: candidates of report A / B, [M+H]+ and [M-H]-, 20 / 40 /
60 eV) and writes data/processed/iceberg/train/{iceberg_sim.parquet, iceberg_sim_keys.json}: one train-like row per
simulated spectrum (ingest_lib "iceberg") and the list of simulated structures, EVALUATION MOLECULES INCLUDED -- that
is the point of arm T, and `fpnet_train --sim-keys/--sim-lib` keeps their real spectra out.

    python scripts/build_iceberg_training.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config, fpnet_data  # noqa: E402

ICEBERG = config.DATA_PROCESSED_DIR / "iceberg"
OUT = ICEBERG / "train"
LIB = "iceberg"
INSTRUMENT = "QTOF (in-silico ICEBERG)"  # simulated as QTOF; instrument family "QTOF", never timsTOF
PROTON = 1.007276466
ADDUCTS = {"[M+H]+": ("positive", PROTON), "[M-H]-": ("negative", -PROTON)}


def main():
    spectra = pd.concat([pd.read_parquet(p) for p in sorted((ICEBERG / "kaggle_out").glob("iceberg_spectra_*.parquet"))],
                        ignore_index=True)
    mass = pd.read_parquet(ICEBERG / "candidates.parquet").set_index("inchikey14")["neutral_mass"]
    top = spectra["intensities"].map(lambda x: float(np.max(x)) if len(x) else 0.0)
    spectra = spectra[top > 0].sort_values(["inchikey14", "adduct", "energy"], kind="stable").reset_index(drop=True)
    frame = pd.DataFrame({
        "inchikey14": spectra["inchikey14"], "ingest_lib": LIB,
        "precursor_mz": spectra["inchikey14"].map(mass).to_numpy() + spectra["adduct"].map(lambda a: ADDUCTS[a][1]).to_numpy(),
        "adduct": spectra["adduct"], "instrument_type": INSTRUMENT,
        "ionization_mode": spectra["adduct"].map(lambda a: ADDUCTS[a][0]),
        "collision_energy_ev": [np.array([e]) for e in spectra["energy"]],
        "ms2_mzs": [np.asarray(m, dtype=np.float64) for m in spectra["mzs"]],
        "ms2_normalized_intensities": [np.asarray(i, dtype=np.float64) / np.max(i) for i in spectra["intensities"]]})
    if frame["precursor_mz"].isna().any():
        raise ValueError("simulated structures without a neutral mass in candidates.parquet")
    keys = sorted(set(frame["inchikey14"]))
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OUT / "iceberg_sim.parquet", index=False, row_group_size=20_000)
    (OUT / "iceberg_sim_keys.json").write_text(json.dumps(keys))
    cohorts, simulated = fpnet_data.load_cohorts(), set(keys)
    pool = set(pd.read_parquet(config.DATA_PROCESSED_DIR / "pool/pool.parquet", columns=["inchikey14"])["inchikey14"])
    print(f"{len(frame):,} simulated spectra of {len(keys):,} structures ({len(simulated - pool):,} not in the pool: no target); "
          f"per cohort: {({name: len(simulated & set(members)) for name, members in cohorts.items()})}; "
          f"structures in no cohort (candidates without real spectra): {len(simulated - set().union(*map(set, cohorts.values()))):,}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
