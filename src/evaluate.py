"""The official CASMI 2026 MRR@25 metric.

Matching rule per overview.txt's "Matching" section: both the prediction
and the answer are passed through RDKit's tautomer canonicalization then
reduced to the first block of their InChIKey (InChIKey14); a prediction is
correct when the two InChIKey14s match. This means stereocenters and
tautomer form are never penalized.

Since metric v14 (LB rerun of 2026-10-09) stereochemistry is removed BEFORE
the tautomer canonicalization: a stereocentre can pin a double bond, so the
same skeleton with and without it could land on two different canonical
tautomers and therefore two different InChIKey14s. Mirrors
`canonicalize_smiles_to_ik14` of the official metric notebook (copy in
discussion/SOLUTIONS/2026-10-12/metric/).
"""
from functools import lru_cache

import numpy as np
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

from src import config

if rdkit.__version__ != config.RDKIT_VERSION_REQUIRED:
    raise RuntimeError(
        f"RDKit {rdkit.__version__} does not match the pinned grader version "
        f"{config.RDKIT_VERSION_REQUIRED}"
    )

RDLogger.DisableLog("rdApp.*")

_TAUTOMER_ENUMERATOR = rdMolStandardize.TautomerEnumerator()


@lru_cache(maxsize=500_000)
def canonicalize_to_inchikey14(smiles: str) -> str | None:
    """Reduce a SMILES string to its stereo-free, tautomer-canonical
    InChIKey14, or None if the SMILES doesn't parse.

    Memoized: the function is pure (same SMILES -> same key), and a single
    MRR@25 evaluation calls it repeatedly on the same strings -- the same
    candidate structure appears in many molecules' top-25 lists, and every
    paired comparison scores the same candidate lists twice (once per arm).
    Measured at ~35 ms per uncached call (RDKit tautomer canonicalization
    dominates), so the cache is the difference between minutes and hours on
    a full-cohort gate. Clear it with
    `canonicalize_to_inchikey14.cache_clear()` if RDKit is ever reconfigured
    mid-process.
    """
    if not isinstance(smiles, str):  # a NaN cell of a dataframe is a non-match, as in the official metric
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        Chem.RemoveStereochemistry(mol)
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


from dataclasses import dataclass

from scipy import stats


@dataclass
class GateResult:
    """Result of a paired comparison gate (spec Section 4.4-4.5)."""
    mean: float
    ci_low: float
    ci_high: float
    n: int
    passed: bool


def paired_repeat_gate(
    deltas: np.ndarray,
    confidence: float = 0.95,
    min_effect_size: float = 0.0,
) -> GateResult:
    """Gate a candidate-vs-baseline comparison from PAIRED per-repeat deltas
    (same fold/molecule split for both arms; delta = candidate - baseline,
    positive = candidate better, since MRR@25 is higher-is-better).

    Uses a one-sample t-interval on the deltas: mean +/- t_crit * (sd /
    sqrt(n)) — the standard error of the paired deltas, NOT a single
    repeat's own spread. This is the exact fix for the DaT-Parkinson
    rung-4 bug, where a multi-repeat mean was checked against 2x a
    single-repeat standard deviation instead of the standard error,
    making real effects unclearable (spec Section 4.4).

    `passed` requires the whole CI to sit above `min_effect_size`, per the
    pre-registered-rule requirement (spec Section 4.5) — a CI that is
    merely positive but below the stated minimum effect size does not
    pass.
    """
    deltas = np.asarray(deltas, dtype=np.float64)
    n = len(deltas)
    if n < 2:
        raise ValueError("paired_repeat_gate requires at least 2 paired repeats")

    mean = float(deltas.mean())
    standard_error = deltas.std(ddof=1) / np.sqrt(n)
    t_crit = stats.t.ppf(1 - (1 - confidence) / 2, df=n - 1)
    ci_low = float(mean - t_crit * standard_error)
    ci_high = float(mean + t_crit * standard_error)
    passed = ci_low > min_effect_size

    return GateResult(mean=mean, ci_low=ci_low, ci_high=ci_high, n=n, passed=passed)


def paired_bootstrap_ci(
    deltas: np.ndarray,
    n_bootstrap: int = 10000,
    confidence: float = 0.95,
    random_state: int | None = None,
) -> tuple[float, float]:
    """Bootstrap CI on the mean of paired deltas. Used when a
    `paired_repeat_gate` verdict sits close to zero: raise `n_bootstrap`
    here and recheck before trusting the verdict (spec Section 4.7) — a
    boundary-hugging CI may be Monte Carlo imprecision, not a true null."""
    deltas = np.asarray(deltas, dtype=np.float64)
    n = len(deltas)
    rng = np.random.default_rng(random_state)
    boot_means = np.empty(n_bootstrap)
    for i in range(n_bootstrap):
        sample = rng.choice(deltas, size=n, replace=True)
        boot_means[i] = sample.mean()
    alpha = 1 - confidence
    ci_low, ci_high = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(ci_low), float(ci_high)
