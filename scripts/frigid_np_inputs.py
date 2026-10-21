"""FRIGID on natural products inputs (sheet docs/research/2026-10-21-frigid-np-sheet.md). From the MIST check's
results (data/processed/mist_np/results.csv, scripts/mist_np_unseen_check.py): the report A molecules unseen by MIST
with an [M+H]+ spectrum (the decision group) and 10 random seen ones (seed 0, pipeline control). One spectrum each,
the [M+H]+ with the most peaks (the input the MIST check measured); true formula. Same folder layout as
scripts/frigid_premise_inputs.py (labels.tsv, split.tsv, spec_files/, subformulae/default_subformulae/, cohort.csv
with a `group` column: "unseen" / "control").

    python scripts/frigid_np_inputs.py [--results data/processed/mist_np/results.csv] [--out kaggle/frigid_np_dataset/data]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.frigid_premise_inputs import to_jsonable  # noqa: E402
from src import class2eval, config, data, mist_view  # noqa: E402

N_CONTROL = 10


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=config.DATA_PROCESSED_DIR / "mist_np/results.csv")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "kaggle/frigid_np_dataset/data")
    args = parser.parse_args()

    res = pd.read_csv(args.results)
    usable = res[res["mist_1mh_t05"].notna()]
    unseen = sorted(usable.loc[usable["unseen"], "inchikey14"])
    seen = sorted(usable.loc[~usable["unseen"], "inchikey14"])
    rng = np.random.default_rng(args.seed)
    control = [seen[i] for i in rng.permutation(len(seen))[:N_CONTROL]]
    groups = {**{k: "unseen" for k in unseen}, **{k: "control" for k in control}}
    print(f"unseen with [M+H]+: {len(unseen)}; control: {len(control)} of {len(seen)} seen")

    meta = pd.read_parquet(config.TRAIN_PARQUET, columns=["ingest_lib", "inchikey14", "normalized_smiles",
                                                          "molecular_formula", "adduct", "precursor_mz", "num_peaks"])
    rows = meta[(meta["ingest_lib"] == class2eval.REPORT_LIB) & (meta["adduct"] == "[M+H]+")
                & meta["inchikey14"].isin(groups) & (meta["num_peaks"] > 0)]
    best = rows.sort_values("num_peaks", ascending=False, kind="stable").drop_duplicates("inchikey14")
    spectra = data.load_rows_by_position(config.TRAIN_PARQUET, best.index.sort_values(),
                                         columns=["ms2_mzs", "ms2_normalized_intensities"])
    spectra.index = best.index.sort_values()

    spec_dir, sub_dir = args.out / "spec_files", args.out / "subformulae" / "default_subformulae"
    spec_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)
    cohort = []
    for key in unseen + control:  # decision group first
        pos = best.index[best["inchikey14"] == key][0]
        r, spec = meta.loc[pos], spectra.loc[pos]
        tree = mist_view.annotate(spec["ms2_mzs"], spec["ms2_normalized_intensities"], float(r["precursor_mz"]),
                                  "[M+H]+", r["molecular_formula"])
        if tree is None:
            print(f"skipped {key}: no annotatable peaks")
            continue
        name = f"np_{len(cohort):03d}"
        (sub_dir / f"{name}.json").write_text(json.dumps(to_jsonable(tree)))
        peaks = "\n".join(f"{m:.6f} {x:.6f}" for m, x in zip(spec["ms2_mzs"], spec["ms2_normalized_intensities"]))
        (spec_dir / f"{name}.ms").write_text(f">compound {name}\n>formula {r['molecular_formula']}\n"
                                             f">parentmass {r['precursor_mz']:.6f}\n>ionization [M+H]+\n\n>ms2\n{peaks}\n")
        cohort.append({"spec": name, "group": groups[key], "inchikey14": key, "smiles": r["normalized_smiles"],
                       "formula": r["molecular_formula"], "precursor_mz": r["precursor_mz"],
                       "n_peaks": int(r["num_peaks"]), "n_annotated": len(tree["output_tbl"]["formula"]),
                       "mist_tanimoto": float(res.set_index("inchikey14").loc[key, "mist_1mh_t05"]), "row": int(pos)})
    c = pd.DataFrame(cohort)
    labels = pd.DataFrame({"dataset": "casmi", "spec": c["spec"], "name": c["spec"], "ionization": "[M+H]+",
                           "formula": c["formula"], "smiles": c["smiles"], "inchikey": c["inchikey14"],
                           "instrument": "QTOF"})
    labels.to_csv(args.out / "labels.tsv", sep="\t", index=False)
    pd.DataFrame({"name": c["spec"], "split": "test"}).to_csv(args.out / "split.tsv", sep="\t", index=False)
    c.to_csv(args.out / "cohort.csv", index=False)
    print(f"written {len(c)} spectra ({c['group'].value_counts().to_dict()}); median annotated peaks "
          f"{c['n_annotated'].median():.0f}; MIST Tanimoto by group {c.groupby('group')['mist_tanimoto'].mean().round(3).to_dict()}")


if __name__ == "__main__":
    main()
