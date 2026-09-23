"""Offline (RDKit) construction of the Channel 2 candidate pool
(Channel 2 spec, Section 3.1). Not imported by the Kaggle notebook.

Per structure: keep the largest fragment (salts/mixtures), plain
InChIKey14 (first block of RDKit's `MolToInchiKey`), neutral monoisotopic
mass of that fragment, Morgan radius-2 2048-bit fingerprint packed to 256
bytes. Charged and multi-fragment entries are flagged and counted, not
dropped.

Key convention: train's `inchikey14` column is the plain InChIKey14 of its
`normalized_smiles` (checked on 5,000 random train structures, 5,000/5,000),
NOT the metric's tautomer-canonical key (`evaluate.canonicalize_to_inchikey14`
differs for ~4% of structures). The pool follows train's convention so pool,
Channel 1 and held-out-truth keys are comparable and COCONUT/train
duplicates collapse. Cost: two tautomer forms can survive as separate
candidates, so key-based harness RR can slightly understate the metric;
Kaggle scoring is unaffected (the metric canonicalizes submitted SMILES).
"""
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
FP_BITS = 2048
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)


def describe_structure(smiles: str) -> dict | None:
    if not isinstance(smiles, str) or not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fragments = Chem.GetMolFrags(mol, asMols=True)
    multi_fragment = len(fragments) > 1
    if multi_fragment:
        mol = max(fragments, key=lambda fragment: fragment.GetNumHeavyAtoms())
    main_smiles = Chem.MolToSmiles(mol)
    inchikey = Chem.MolToInchiKey(mol)
    if not inchikey:
        return None
    key = inchikey.split("-")[0]
    return {
        "inchikey14": key,
        "smiles": main_smiles,
        "neutral_mass": float(rdMolDescriptors.CalcExactMolWt(mol)),
        "charged": Chem.GetFormalCharge(mol) != 0,
        "multi_fragment": multi_fragment,
        "fingerprint": np.packbits(_MORGAN.GetFingerprintAsNumPy(mol).astype(np.uint8)),
    }


def assemble_pool(coconut: list, train: list) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """COCONUT rows first (deduplicated by key, source "coconut"), then
    train structures whose own `inchikey14` is not already present (source
    "train"). Train rows keep train's own key so the harness can match
    held-out truths by key; `train_key_mismatch` counts rows where it
    differs from the recomputed key (expected 0 -- investigate if not)."""
    report = {"coconut_unparsable": 0, "coconut_duplicates": 0, "train_unparsable": 0, "train_key_mismatch": 0}
    rows, fingerprints, seen = [], [], set()

    def add(key, description, source):
        rows.append(
            {
                "inchikey14": key,
                "smiles": description["smiles"],
                "neutral_mass": description["neutral_mass"],
                "source": source,
                "charged": description["charged"],
                "multi_fragment": description["multi_fragment"],
            }
        )
        fingerprints.append(description["fingerprint"])
        seen.add(key)

    for description in coconut:
        if description is None:
            report["coconut_unparsable"] += 1
        elif description["inchikey14"] in seen:
            report["coconut_duplicates"] += 1
        else:
            add(description["inchikey14"], description, "coconut")

    for key, description in train:
        if description is None:
            report["train_unparsable"] += 1
            continue
        if description["inchikey14"] != key:
            report["train_key_mismatch"] += 1
        if key not in seen:
            add(key, description, "train")

    frame = pd.DataFrame(rows, columns=["inchikey14", "smiles", "neutral_mass", "source", "charged", "multi_fragment"])
    report["pool_size"] = len(frame)
    report["from_coconut"] = int((frame["source"] == "coconut").sum())
    report["from_train"] = int((frame["source"] == "train").sum())
    report["charged"] = int(frame["charged"].sum())
    report["multi_fragment"] = int(frame["multi_fragment"].sum())
    fps = np.stack(fingerprints) if fingerprints else np.empty((0, FP_BITS // 8), np.uint8)
    return frame, fps, report
