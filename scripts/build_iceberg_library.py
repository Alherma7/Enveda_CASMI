"""ICEBERG-simulated spectra (Kaggle kernel `kaggle/iceberg_simulate`) -> simulated libraries in the ISDB format
(experiment sheet docs/research/2026-10-05-iceberg-experiment-sheet.md, step 1).

Per structure and adduct, the spectra of the simulated collision energies are summed (each normalised to unit total
intensity first, peaks within 0.002 Da merged), the same "energy sum" idea as the ISDB files, so `src/simlib.py`
reads them unchanged: one spectrum per inchikey14, polarity +1 for [M+H]+ and -1 for [M-H]-.

    python scripts/build_iceberg_library.py --spectra <folder with iceberg_spectra_*.parquet>

Writes data/processed/iceberg/iceberg_library_{pos,neg}.parquet and prints coverage of the candidate list.

`--simulator glacier` does the same for the GLACIER run (kernel `kaggle/glacier_simulate`, sheet
docs/research/2026-10-13-glacier-premise-sheet.md): reads glacier_spectra_*.parquet, writes
data/processed/glacier/glacier_library_pos.parquet ([M+H]+ only). The candidate list is the ICEBERG one plus, when
it exists, data/processed/glacier/candidates_e180.parquet; `--spectra` takes one folder per kernel run.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402

OUT = config.DATA_PROCESSED_DIR / "iceberg"
PROTON = 1.007276466
ADDUCTS = {"[M+H]+": ("pos", 1.0, PROTON), "[M-H]-": ("neg", -1.0, -PROTON)}
MERGE_DA = 0.002


def energy_sum(mz_lists, intensity_lists) -> tuple[np.ndarray, np.ndarray]:
    """Sum of the spectra after scaling each to unit total; peaks closer than MERGE_DA are merged; max = 1."""
    mzs, weights = [], []
    for mz, intensity in zip(mz_lists, intensity_lists):
        intensity = np.asarray(intensity, dtype=np.float64)
        if len(intensity) and intensity.sum() > 0:
            mzs.append(np.asarray(mz, dtype=np.float64))
            weights.append(intensity / intensity.sum())
    if not mzs:
        return np.zeros(0), np.zeros(0)
    mz, weight = np.concatenate(mzs), np.concatenate(weights)
    order = np.argsort(mz)
    mz, weight = mz[order], weight[order]
    group = np.concatenate([[0], np.cumsum(np.diff(mz) > MERGE_DA)])
    total = np.bincount(group, weights=weight)
    centre = np.bincount(group, weights=weight * mz) / total
    return centre, total / total.max()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spectra", type=Path, nargs="+", required=True, help="one folder per kernel run")
    parser.add_argument("--simulator", choices=("iceberg", "glacier"), default="iceberg")
    args = parser.parse_args()
    out = config.DATA_PROCESSED_DIR / args.simulator
    out.mkdir(parents=True, exist_ok=True)
    spectra = pd.concat([pd.read_parquet(p) for folder in args.spectra
                         for p in sorted(folder.glob(f"{args.simulator}_spectra_*.parquet"))])
    cand = pd.read_parquet(OUT / "candidates.parquet")
    extra = out / "candidates_e180.parquet"  # cohort E (scripts/export_e180_candidates.py), simulated in a second run
    if extra.exists():
        cand = pd.concat([cand, pd.read_parquet(extra)], ignore_index=True)
    mass = dict(zip(cand["inchikey14"], cand["neutral_mass"]))
    print(f"{len(spectra):,} simulated spectra of {spectra['inchikey14'].nunique():,} structures; "
          f"energies {sorted(spectra['energy'].unique())}")
    for adduct, (name, polarity, shift) in ADDUCTS.items():
        if not (spectra["adduct"] == adduct).any():
            continue
        rows = []
        for key, sub in spectra[spectra["adduct"] == adduct].groupby("inchikey14", sort=True):
            mz, intensity = energy_sum(sub["mzs"], sub["intensities"])
            if len(mz):
                rows.append({"inchikey14": key, "precursor_mz": mass[key] + shift, "ms2_mzs": mz,
                             "ms2_normalized_intensities": intensity, "polarity": polarity, "n_energies": len(sub)})
        frame = pd.DataFrame(rows)
        frame.to_parquet(out / f"{args.simulator}_library_{name}.parquet", index=False)
        above = np.mean([len(mz) and mz.max() > precursor + 0.5 for mz, precursor in zip(frame["ms2_mzs"], frame["precursor_mz"])])
        print(f"{adduct}: {len(frame):,} structures ({len(frame) / len(cand):.1%} of the candidate list), "
              f"median peaks {int(frame['ms2_mzs'].map(len).median())}, "
              f"all energies present {np.mean(frame['n_energies'] == frame['n_energies'].max()):.1%}, "
              f"with a peak above the precursor {above:.1%}")


if __name__ == "__main__":
    main()
