"""FRIGID premise inputs (sheet docs/research/2026-10-16-frigid-premise-sheet.md). Picks 100 enveda-180 structures
with an [M+H]+ spectrum, outside FRIGID's benchmark exclusion list (MassSpecGym + NPLIB1, so MIST never saw them) and
without spectra in any other train library; one spectrum each (most peaks); true formula. Writes a MIST-style data
folder for FRIGID's scripts/benchmark_spec2mol.py (labels.tsv, split.tsv, spec_files/*.ms,
subformulae/default_subformulae/*.json; all split "test") plus cohort.csv with the truths.

    python scripts/frigid_premise_inputs.py --exclude <exclude_inchikeys.csv> [--n 100] [--out kaggle/frigid_premise_dataset/data]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config, data, mist_view  # noqa: E402

LIB = "enveda-180"


def to_jsonable(tree: dict) -> dict:
    tbl = tree["output_tbl"]
    return {**{k: v for k, v in tree.items() if k != "output_tbl"},
            "output_tbl": {k: [x.item() if hasattr(x, "item") else x for x in v] for k, v in tbl.items()}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exclude", type=Path, required=True, help="FRIGID data/exclude_inchikeys.csv")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "kaggle/frigid_premise_dataset/data")
    args = parser.parse_args()

    meta = pd.read_parquet(config.TRAIN_PARQUET, columns=["ingest_lib", "inchikey14", "normalized_smiles",
                                                          "molecular_formula", "adduct", "ionization_mode",
                                                          "precursor_mz", "num_peaks"])
    excluded = set(pd.read_csv(args.exclude)["inchi"].astype(str).str[:14])
    other_libs = set(meta.loc[meta["ingest_lib"] != LIB, "inchikey14"])
    rows = meta[(meta["ingest_lib"] == LIB) & (meta["adduct"] == "[M+H]+") & (meta["ionization_mode"] == "positive")]
    keys = sorted(set(rows["inchikey14"]) - excluded - other_libs)
    print(f"enveda-180 [M+H]+ structures: {rows['inchikey14'].nunique():,}; outside the exclusion list and other "
          f"libraries: {len(keys):,} (excluded list {len(excluded):,})")
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(keys))

    spec_dir, sub_dir = args.out / "spec_files", args.out / "subformulae" / "default_subformulae"
    spec_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)
    cohort, skipped = [], 0
    for i in order:
        if len(cohort) == args.n:
            break
        key = keys[i]
        cand = rows[rows["inchikey14"] == key].sort_values("num_peaks", ascending=False)
        best = cand.index[0]
        spec = data.load_rows_by_position(config.TRAIN_PARQUET, pd.Index([best]),
                                          columns=["ms2_mzs", "ms2_normalized_intensities"]).iloc[0]
        r = meta.loc[best]
        tree = mist_view.annotate(spec["ms2_mzs"], spec["ms2_normalized_intensities"], float(r["precursor_mz"]),
                                  "[M+H]+", r["molecular_formula"])
        if tree is None:
            skipped += 1
            continue
        name = f"e180_{len(cohort):03d}"
        (sub_dir / f"{name}.json").write_text(json.dumps(to_jsonable(tree)))
        peaks = "\n".join(f"{m:.6f} {x:.6f}" for m, x in zip(spec["ms2_mzs"], spec["ms2_normalized_intensities"]))
        (spec_dir / f"{name}.ms").write_text(f">compound {name}\n>formula {r['molecular_formula']}\n"
                                             f">parentmass {r['precursor_mz']:.6f}\n>ionization [M+H]+\n\n>ms2\n{peaks}\n")
        cohort.append({"spec": name, "inchikey14": key, "smiles": r["normalized_smiles"],
                       "formula": r["molecular_formula"], "precursor_mz": r["precursor_mz"],
                       "n_peaks": int(r["num_peaks"]), "n_annotated": len(tree["output_tbl"]["formula"]),
                       "row": int(best)})
    c = pd.DataFrame(cohort)
    labels = pd.DataFrame({"dataset": "casmi", "spec": c["spec"], "name": c["spec"], "ionization": "[M+H]+",
                           "formula": c["formula"], "smiles": c["smiles"], "inchikey": c["inchikey14"],
                           "instrument": "QTOF"})
    labels.to_csv(args.out / "labels.tsv", sep="\t", index=False)
    pd.DataFrame({"name": c["spec"], "split": "test"}).to_csv(args.out / "split.tsv", sep="\t", index=False)
    c.to_csv(args.out / "cohort.csv", index=False)
    print(f"written {len(c)} molecules ({skipped} skipped: no annotatable peaks); median annotated peaks "
          f"{c['n_annotated'].median():.0f}; median mass {c['precursor_mz'].median():.1f}")


if __name__ == "__main__":
    main()
