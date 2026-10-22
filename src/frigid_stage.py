"""FRIGID inside the submission (docs/research/2026-10-22-frigid-submission-feasibility-sheet.md, step 2).

Main-pipeline side, no FRIGID imports: after the v43 lists are written, `select` orders the molecules the ranker is least
sure about (lowest raw top ranker score, recorded by `channel2.predict_channel2(diagnostics=...)`) that have an
[M+H]+ spectrum; the formula is the one of our first neutral candidate (step 0: right for 74 % of the hard molecules).
`write_inputs` writes FRIGID's input folder (same layout as scripts/frigid_np_inputs.py). The generation itself runs
in a subprocess (`src/frigid_driver.py`); `merge` then puts each molecule's first FRIGID proposal at rank `rank` of its
list (step 0: rank 3) and rewrites submission.csv only if every check passes.

    python -m src.frigid_stage merge --submission S --proposals P --order O [--rank 3]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

MH = "[M+H]+"
RANK = 3
FRIGID_ATOMS = {"C", "O", "P", "N", "S", "Cl", "F", "H"}  # mist/data/datasets.py VALID_ATOMS: others are dropped
N_FORMULA_TRIES = 3  # our first 3 candidates: the first neutral, MIST-valid formula among them is used


def frigid_formula_ok(formula: str) -> bool:
    """Only FRIGID's elements (its loader silently drops molecules with any other)."""
    import re

    return bool(formula) and set(re.findall(r"[A-Z][a-z]?", formula)) <= FRIGID_ATOMS


def metric_key(smiles: str) -> str | None:
    """The metric identity (stereo-free, tautomer-canonical InChIKey14) as `src.evaluate.canonicalize_to_inchikey14`,
    without its RDKit version guard: the merge runs in FRIGID's environment (RDKit 2026.09.1, not the grader's pin);
    it only decides which SMILES are repeats, the grader recomputes every key itself."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.MolStandardize import rdMolStandardize

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return None
    try:
        Chem.RemoveStereochemistry(mol)
        key = Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(mol))
    except Exception:  # noqa: BLE001
        return None
    return key.split("-")[0] if key else None


def read_proposals(path: Path) -> pd.DataFrame:
    """proposals.csv without a last line cut off by a kill (no final newline): a cut SMILES can still parse."""
    import io

    text = path.read_text() if path.exists() else ""
    if text and not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]
    if not text.strip():
        return pd.DataFrame(columns=["name", "seconds", "n_matched", "proposals"])
    return pd.read_csv(io.StringIO(text), dtype={"proposals": str})


def best_mh_spectra(test_df: pd.DataFrame) -> dict[str, pd.Series]:
    """molecule_id -> its [M+H]+ spectrum with the most peaks (the input the 2026-10-21 run measured)."""
    mh = test_df[test_df["adduct"] == MH]
    n_peaks = mh["ms2_mzs"].map(len)
    best = mh.assign(_n=n_peaks)[n_peaks > 0].sort_values("_n", ascending=False, kind="stable")
    return {m: row for m, row in best.drop_duplicates("molecule_id").set_index("molecule_id").iterrows()}


def neutral_formula(smiles: str) -> str | None:
    """RDKit formula of a neutral single-fragment structure; None for charged, multi-fragment or unparsable ones."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    if not isinstance(smiles, str) or "." in smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or any(atom.GetFormalCharge() for atom in mol.GetAtoms()):
        return None
    return CalcMolFormula(mol)


def select(test_df: pd.DataFrame, diagnostics: dict, frame: pd.DataFrame, valid_formula=None) -> list[dict]:
    """Molecules in FRIGID order: lowest raw top ranker score first; only those with a score, an [M+H]+ spectrum and a
    usable formula among our first candidates. `valid_formula(formula) -> bool` (MIST's element check)."""
    spectra = best_mh_spectra(test_df)
    lists = dict(zip(frame["molecule_id"], frame["smiles"].fillna("").str.split(";")))
    picked = []
    for molecule_id, diag in diagnostics.items():
        score = diag.get("top_raw")
        if score is None or not np.isfinite(score) or molecule_id not in spectra:
            continue
        for smiles in lists.get(molecule_id, [])[:N_FORMULA_TRIES]:
            formula = neutral_formula(smiles)
            if formula and (valid_formula is None or valid_formula(formula)):
                picked.append({"molecule_id": molecule_id, "top_raw": float(score), "formula": formula,
                               "smiles": smiles, "spectrum": spectra[molecule_id]})
                break
    return sorted(picked, key=lambda r: (r["top_raw"], r["molecule_id"]))


def _inchikey(smiles: str) -> str:
    from rdkit import Chem

    return Chem.MolToInchiKey(Chem.MolFromSmiles(smiles))


def _jsonable(tree: dict) -> dict:  # scripts/frigid_premise_inputs.to_jsonable
    tbl = tree["output_tbl"]
    return {**{k: v for k, v in tree.items() if k != "output_tbl"},
            "output_tbl": {k: [x.item() if hasattr(x, "item") else x for x in v] for k, v in tbl.items()}}


def write_inputs(selected: list[dict], out: Path) -> pd.DataFrame:
    """FRIGID's input folder for `selected` (in order); returns the order table (name, molecule_id, formula, top_raw).
    The labels' SMILES is our candidate with the chosen formula: FRIGID reads the target formula from it (and nothing
    else: proposals are ordered by similarity to the predicted fingerprint)."""
    from src import mist_view  # torch + RDKit only here

    spec_dir, sub_dir = out / "spec_files", out / "subformulae" / "default_subformulae"
    spec_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)
    order = []
    for r in selected:
        s = r["spectrum"]
        mz = np.asarray(s["ms2_mzs"], dtype=np.float64)
        inten = np.asarray(s["ms2_normalized_intensities"], dtype=np.float64)
        tree = mist_view.annotate(mz, inten, float(s["precursor_mz"]), MH, r["formula"])
        if tree is None:
            continue
        name = f"m{len(order):04d}"
        (sub_dir / f"{name}.json").write_text(json.dumps(_jsonable(tree)))
        peaks = "\n".join(f"{m:.6f} {x:.6f}" for m, x in zip(mz, inten))
        (spec_dir / f"{name}.ms").write_text(f">compound {name}\n>formula {r['formula']}\n"
                                             f">parentmass {float(s['precursor_mz']):.6f}\n>ionization {MH}\n\n>ms2\n{peaks}\n")
        order.append({"name": name, "molecule_id": r["molecule_id"], "formula": r["formula"], "smiles": r["smiles"],
                      "top_raw": r["top_raw"]})
    o = pd.DataFrame(order, columns=["name", "molecule_id", "formula", "smiles", "top_raw"])
    pd.DataFrame({"dataset": "casmi", "spec": o["name"], "name": o["name"], "ionization": MH, "formula": o["formula"],
                  "smiles": o["smiles"], "inchikey": [_inchikey(x) for x in o["smiles"]],
                  "instrument": "QTOF"}).to_csv(out / "labels.tsv", sep="\t",
                                                                                      index=False)
    pd.DataFrame({"name": o["name"], "split": "test"}).to_csv(out / "split.tsv", sep="\t", index=False)
    o.to_csv(out / "order.csv", index=False)
    return o


def insert_proposal(smiles: list[str], proposal: str, rank: int, key_fn, topn: int = 25) -> list[str]:
    """`proposal` at 1-based `rank` of `smiles`; unchanged if its metric key already sits above `rank` (or it does not
    parse); a lower copy of the same key moves up instead of being repeated."""
    key = key_fn(proposal)
    if key is None:
        return smiles
    keys = [key_fn(s) for s in smiles]
    if key in keys[:rank - 1]:
        return smiles
    rest = [s for s, k in zip(smiles, keys) if k != key]
    return (rest[:rank - 1] + [proposal] + rest[rank - 1:])[:topn]


def merge(submission: Path, proposals: Path, order: Path, rank: int = RANK, key_fn=None, log=print) -> dict:
    """Insert each processed molecule's first FRIGID proposal into submission.csv (rewritten in place, atomically, only
    if something changed and the result passes the format checks; otherwise the file is not touched)."""
    key_fn = key_fn or metric_key
    sub = pd.read_csv(submission)
    props = read_proposals(proposals)
    if props.empty:
        log("frigid merge: no proposals; submission untouched")
        return {"changed": 0}
    names = pd.read_csv(order).set_index("name")["molecule_id"]
    first = {names[n]: p.split("|")[0] for n, p in zip(props["name"], props["proposals"].fillna(""))
             if n in names.index and p}
    lists = sub["smiles"].fillna("").str.split(";")
    new_lists, changed, rejected = [], 0, 0
    for molecule_id, current in zip(sub["molecule_id"], lists):
        updated = insert_proposal(current, first[molecule_id], rank, key_fn) if molecule_id in first else current
        if updated != current and not (0 < len(updated) <= 25 and all(updated) and len(set(updated)) == len(updated)):
            updated, rejected = current, rejected + 1  # a bad row keeps its v43 list; the others still change
        changed += updated != current
        new_lists.append(updated)
    stats = {"processed": len(props), "with_proposal": len(first), "changed": changed, "rejected": rejected}
    if not changed:
        log(f"frigid merge: {stats}; submission untouched")
        return stats
    out = sub.copy()
    out["smiles"] = [";".join(s) for s in new_lists]
    lengths = out["smiles"].str.count(";") + 1
    assert out["molecule_id"].equals(sub["molecule_id"]), "molecule order changed"
    assert out["smiles"].notna().all() and (out["smiles"] != "").all() and lengths.max() <= 25, "bad rows"
    tmp = submission.with_suffix(".frigid.tmp")
    out.to_csv(tmp, index=False)
    os.replace(tmp, submission)
    log(f"frigid merge: {stats}; submission rewritten")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--submission", type=Path, required=True)
    m.add_argument("--proposals", type=Path, required=True)
    m.add_argument("--order", type=Path, required=True)
    m.add_argument("--rank", type=int, default=RANK)
    args = ap.parse_args()
    merge(args.submission, args.proposals, args.order, args.rank)


if __name__ == "__main__":
    main()
