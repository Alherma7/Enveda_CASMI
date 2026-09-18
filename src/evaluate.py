"""The official CASMI 2026 MRR@25 metric.

Matching rule per overview.txt's "Matching" section: both the prediction
and the answer are passed through RDKit's tautomer canonicalization then
reduced to the first block of their InChIKey (InChIKey14); a prediction is
correct when the two InChIKey14s match. This means stereocenters and
tautomer form are never penalized.
"""
import numpy as np
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from src import config

assert rdkit.__version__ == config.RDKIT_VERSION_REQUIRED, (
    f"RDKit {rdkit.__version__} does not match the pinned grader version "
    f"{config.RDKIT_VERSION_REQUIRED}"
)

RDLogger.DisableLog("rdApp.*")

_TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator()


def canonicalize_to_inchikey14(smiles: str) -> str | None:
    """Reduce a SMILES string to its tautomer-canonical InChIKey14, or None
    if the SMILES doesn't parse."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        canonical = _TAUTOMER_ENUMERATOR.Canonicalize(mol)
        inchikey = Chem.MolToInchiKey(canonical)
    except Exception:
        return None
    if not inchikey:
        return None
    return inchikey.split("-")[0]


def reciprocal_rank(predicted_smiles: list[str], true_smiles: str, k: int = 25) -> float:
    """Reciprocal rank of the first correct candidate among the first `k`,
    matching by InChIKey14. Raises ValueError if `true_smiles` itself
    doesn't parse — that indicates a data problem, not a scoring outcome."""
    true_key = canonicalize_to_inchikey14(true_smiles)
    if true_key is None:
        raise ValueError(f"Answer SMILES did not parse: {true_smiles!r}")
    for rank, smiles in enumerate(predicted_smiles[:k], start=1):
        if canonicalize_to_inchikey14(smiles) == true_key:
            return 1.0 / rank
    return 0.0


def mrr_at_25(predictions: dict[str, list[str]], answers: dict[str, str]) -> float:
    """Mean reciprocal rank @ 25 across every molecule in `answers`. A
    molecule with no entry in `predictions` scores 0, matching the
    competition's own rule that a molecule scores 0 if none of the guesses
    (including zero guesses) is correct."""
    scores = [
        reciprocal_rank(predictions.get(molecule_id, []), true_smiles)
        for molecule_id, true_smiles in answers.items()
    ]
    return float(np.mean(scores))
