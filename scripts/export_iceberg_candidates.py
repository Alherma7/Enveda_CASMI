"""Candidate structures of report A and report B to simulate with ICEBERG (experiment sheet
docs/research/2026-10-05-iceberg-experiment-sheet.md, step 1).

Collects every pool row that is a candidate in notebook 05's saved draws (conditions A2, A1, B2) and writes the
distinct structures to data/processed/iceberg/candidates.parquet (inchikey14, smiles, cohorts). Also prints what the
cohorts' query spectra look like (adduct, collision energy, instrument), read from train metadata columns only, to
choose the simulation settings.

    python scripts/export_iceberg_candidates.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import channel2, class2eval, config, fpnet_data  # noqa: E402
from src import pool as pool_mod  # noqa: E402
from isdb_library_report_a import cohort_setup, load_runs  # noqa: E402

OUT = config.DATA_PROCESSED_DIR / "iceberg"
META_COLS = ["inchikey14", "ingest_lib", "adduct", "ionization_mode", "instrument_type", "collision_energy_ev"]


def main():
    pool = pool_mod.load_pool()
    rows = {}  # pool row -> set of cohorts
    for cohort in ("A", "B"):
        _, _, tags, excl = cohort_setup(cohort, pool)
        runs, _ = load_runs(tags)
        n_lists = 0
        for tag in tags:
            for run in runs[tag]:
                for truth, ev in run["evidence"].items():
                    cand = channel2._candidates(ev, pool, excl[tag], dict(run["lib"].get(truth, [])))
                    n_lists += 1
                    for row in cand.tolist():
                        rows.setdefault(row, set()).add(cohort)
        print(f"report {cohort}: {n_lists:,} candidate lists")
    index = sorted(rows)
    frame = pd.DataFrame({"inchikey14": pool.inchikey14[index], "smiles": pool.smiles[index],
                          "neutral_mass": pool.neutral_mass[index], "cohorts": ["".join(sorted(rows[i])) for i in index]})
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(OUT / "candidates.parquet", index=False)
    print(f"distinct candidate structures: {len(frame):,}")
    print(frame["cohorts"].value_counts().to_string())
    print(frame["neutral_mass"].describe(percentiles=[0.5, 0.9, 0.99]).round(1).to_string())

    cohorts = fpnet_data.load_cohorts()
    meta = pq.read_table(config.TRAIN_PARQUET, columns=META_COLS).to_pandas()
    for name, held, libs in (("A", cohorts["report_a"], (class2eval.REPORT_LIB,)), ("B", cohorts["report_b"], class2eval.REPORT_B_LIBS)):
        q = meta[meta["inchikey14"].isin(set(held)) & meta["ingest_lib"].isin(libs)]
        print(f"\n=== report {name}: {len(q):,} query spectra of {q['inchikey14'].nunique()} molecules")
        print("adduct:\n" + q["adduct"].value_counts(dropna=False).head(8).to_string())
        print("instrument:\n" + q["instrument_type"].value_counts(dropna=False).head(6).to_string())
        # one value, a ladder of several values, or missing
        ladders = q["collision_energy_ev"].map(lambda x: tuple(np.round(np.atleast_1d(x).astype(float), 0)) if x is not None else ())
        ladders = ladders.map(lambda t: tuple(v for v in t if np.isfinite(v)))
        print(f"collision energy: missing {np.mean(ladders.map(len) == 0):.1%}; several energies in one spectrum "
              f"{np.mean(ladders.map(len) > 1):.1%}")
        print("most common energy settings (eV):\n" + ladders.value_counts().head(10).to_string())


if __name__ == "__main__":
    main()
