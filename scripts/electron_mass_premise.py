"""Electron-mass premise (sheet docs/research/2026-10-16-electron-mass-sheet.md, step 0). Signed precursor error
(measured neutral mass minus the structure's monoisotopic mass) per library, ionisation mode and adduct, for the
ten test adducts. The host says the hidden test was corrected by -0.000548 Da on positive-mode m/z and
enveda-180 in train.parquet was not; the premise holds if enveda-180 positive mode sits ~+0.000548 Da above the
public libraries and its own negative mode.

    python scripts/electron_mass_premise.py [--train data/raw/train.parquet] [--out data/processed/electron_mass]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config, features  # noqa: E402

RDLogger.DisableLog("rdApp.*")
SHIFT = 0.000548


def exact_masses(smiles: pd.Series) -> pd.Series:
    unique = smiles.dropna().unique()
    masses = {}
    for s in unique:
        mol = Chem.MolFromSmiles(s)
        masses[s] = ExactMolWt(mol) if mol is not None else np.nan
    return smiles.map(masses)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=ROOT / "data/raw/train.parquet")
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/electron_mass")
    args = parser.parse_args()

    cols = ["ingest_lib", "adduct", "ionization_mode", "normalized_smiles", "precursor_mz"]
    df = pd.read_parquet(args.train, columns=cols)
    df = df[df["adduct"].isin(config.ADDUCTS)].reset_index(drop=True)
    print(f"rows with a test adduct: {len(df):,}; unique structures: {df['normalized_smiles'].nunique():,}")
    df["exact"] = exact_masses(df["normalized_smiles"])
    df["neutral"] = features.neutral_mass(df["precursor_mz"].to_numpy(), df["adduct"].to_numpy())
    df["err_da"] = df["neutral"] - df["exact"]
    df["err_ppm"] = df["err_da"] / df["exact"] * 1e6
    # Only well-measured rows: drop gross mismatches (wrong structure/adduct, 2-decimal libraries' rounding).
    ok = df["err_da"].abs() < 0.01
    print(f"rows within 0.01 Da: {ok.mean():.1%}")
    d = df[ok]

    by_mode = (d.groupby(["ingest_lib", "ionization_mode"])
               .agg(n=("err_da", "size"), median_da=("err_da", "median"), median_ppm=("err_ppm", "median"),
                    iqr_da=("err_da", lambda x: x.quantile(0.75) - x.quantile(0.25)))
               .reset_index().sort_values(["ionization_mode", "ingest_lib"]))
    by_adduct = (d.groupby(["ingest_lib", "adduct"])
                 .agg(n=("err_da", "size"), median_da=("err_da", "median"), median_ppm=("err_ppm", "median"))
                 .reset_index())
    args.out.mkdir(parents=True, exist_ok=True)
    by_mode.to_csv(args.out / "by_library_mode.csv", index=False)
    by_adduct.to_csv(args.out / "by_library_adduct.csv", index=False)

    pd.set_option("display.width", 200)
    print("\nSigned error (measured neutral - exact), Da, rows within 0.01 Da:")
    print(by_mode.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    e = by_adduct[by_adduct["ingest_lib"].str.startswith("enveda")]
    print("\nenveda libraries by adduct:")
    print(e.to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    pub = by_mode[~by_mode["ingest_lib"].str.startswith("enveda")]
    for mode in ("positive", "negative"):
        p = pub[pub["ionization_mode"] == mode]
        ref = np.average(p["median_da"], weights=p["n"]) if len(p) else np.nan
        print(f"\n{mode}: public libraries' weighted median = {ref:+.6f} Da")
        for lib in ("enveda-180", "enveda-np-examples"):
            row = by_mode[(by_mode["ingest_lib"] == lib) & (by_mode["ionization_mode"] == mode)]
            if len(row):
                gap = row["median_da"].iloc[0] - ref
                print(f"  {lib}: {row['median_da'].iloc[0]:+.6f} Da, gap to public {gap:+.6f} Da "
                      f"({gap / SHIFT:+.2f} electron masses)")


if __name__ == "__main__":
    main()
