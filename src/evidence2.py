"""Second evidence block for the gate-free ranker (sheet 2026-10-20-ranker-feature-families): the feature families of
Özer's public engine we never had, reimplemented from our own reading of it (2026-09-30-ozer-ranker-study.md, Section
1): subformula explanation, FPNet softmax / thresholded views, analog aggregates incl. natural-product-only analogs,
and a few priors. Pure functions shared by the dataset builder and the submission (through channel2.candidate_arrays).
Element-count head: not here, it needs an FPNet head we do not have."""
from collections import Counter
from functools import lru_cache

import numpy as np

from src import channel2, config
from src.evidence import _rank

H_MASS = 1.00782503207
SUB_TOL_DA = 0.005  # as fragments.TOL_DA
MAX_HEAVY_COMBOS = 1_000_000
ANALOG_PAIR_MIN = 0.5


@lru_cache(maxsize=200_000)
def element_counts(smiles: str) -> tuple:
    """((symbol, count), ...) sorted, hydrogens included; () if RDKit cannot read it."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return ()
    counts = {}
    for atom in mol.GetAtoms():
        counts[atom.GetSymbol()] = counts.get(atom.GetSymbol(), 0) + 1
        if atom.GetTotalNumHs():
            counts["H"] = counts.get("H", 0) + atom.GetTotalNumHs()
    return tuple(sorted(counts.items()))


@lru_cache(maxsize=256)  # up to 8 MB each; candidates of one window share few formulas
def heavy_masses(formula: tuple) -> tuple[np.ndarray, int] | None:
    """Masses of every sub-multiset of the formula's non-hydrogen atoms (sorted) and its hydrogen count; None when
    there are more than MAX_HEAVY_COMBOS combinations."""
    from rdkit import Chem

    table = Chem.GetPeriodicTable()
    heavy = [(el, n) for el, n in formula if el != "H"]
    n_h = dict(formula).get("H", 0)
    if int(np.prod([n + 1 for _, n in heavy], dtype=np.float64)) > MAX_HEAVY_COMBOS:
        return None
    masses = np.zeros(1)
    for el, n in heavy:
        masses = (masses[:, None] + np.arange(n + 1)[None, :] * table.GetMostCommonIsotopeMass(el)).ravel()
    return np.sort(masses), n_h


def subformula_explained(formula: tuple, spectra) -> tuple[float, float, float] | None:
    """Mean over spectra of (explained intensity, explained peak count, explained share of the 10 most intense peaks).
    A peak is explained when some sub-formula with 0..n_H+1 hydrogens (one extra for protonation) gives the ion mass
    within SUB_TOL_DA. `spectra` as fragments.query_spectra. None without formula, spectra or within the combo cap."""
    found = heavy_masses(formula) if formula else None
    if found is None or not spectra:
        return None
    masses, n_h = found
    scores, counts, top = [], [], []
    for mz, inten, positive in spectra:
        target = np.asarray(mz, float) + (config.ELECTRON_MASS if positive else -config.ELECTRON_MASS)
        need = target[:, None] - np.arange(n_h + 2)[None, :] * H_MASS  # heavy-atom mass needed per hydrogen count
        lo = np.searchsorted(masses, need - SUB_TOL_DA, "left")
        hi = np.searchsorted(masses, need + SUB_TOL_DA, "right")
        ok = (hi > lo).any(axis=1)
        scores.append(float(inten[ok].sum()))
        counts.append(float(ok.sum()))
        best = np.argsort(-inten, kind="stable")[:10]
        top.append(float(ok[best].mean()))
    return float(np.mean(scores)), float(np.mean(counts)), float(np.mean(top))


def _formula_columns(smiles, spectra) -> dict:
    n = len(smiles)
    formulas = [element_counts(str(s)) for s in smiles]
    count = Counter(formulas)
    per_formula = {f: subformula_explained(f, spectra) for f in set(formulas)}
    vals = np.array([per_formula[f] or (0.0, 0.0, 0.0) for f in formulas], dtype=np.float64).reshape(n, 3)
    sub = vals[:, 0]
    share = np.array([count[f] for f in formulas], dtype=np.float64) / n
    top_formulas = {f for f, v in per_formula.items() if v is not None and v[0] == sub.max()}
    return {"sub_explained": sub, "sub_count": vals[:, 1], "sub_top10": vals[:, 2], "sub_rank": _rank(sub),
            "sub_gap": sub.max(initial=0.0) - sub, "formula_share": share,
            "n_formulas": np.full(n, float(len(per_formula))),
            "formula_is_top": np.array([f in top_formulas for f in formulas], dtype=np.float64),
            "n_heavy": np.array([sum(c for el, c in f if el != "H") for f in formulas], dtype=np.float64)}


def _fp_columns(n: int, fp_bits_packed, z, fp_raw) -> dict:
    """Softmax over the group of the standardized f . z, its entropy and top-2 gap, Tanimoto to the thresholded
    prediction, bit count. No Bernoulli log-likelihood: it equals f . z plus a per-group constant (sum b*log p +
    (1-b)*log(1-p) = b . z + sum log(1-p)), so it would duplicate fp_raw / fp_rank / fp_gap_to_max. Missing FPNet
    logits: zeros."""
    if z is None or fp_bits_packed is None or fp_raw is None:
        zeros = np.zeros(n)
        return {"fp_softmax": zeros, "fp_entropy": zeros, "fp_top2_gap": zeros, "fp_tan_thr": zeros, "fp_nbits": zeros}
    z = np.asarray(z, np.float64)
    bits = np.unpackbits(np.asarray(fp_bits_packed), axis=1, count=len(z)).astype(np.float64)
    std = channel2.standardize(np.asarray(fp_raw, np.float64))
    soft = np.exp(std - std.max())
    soft /= soft.sum()
    entropy = float(-(soft * np.log(np.clip(soft, 1e-300, None))).sum())
    top = np.sort(std)[::-1]
    thr = (z > 0).astype(np.float64)
    inter = bits @ thr
    union = bits.sum(axis=1) + thr.sum() - inter
    return {"fp_softmax": soft, "fp_entropy": np.full(n, entropy),
            "fp_top2_gap": np.full(n, top[0] - top[1] if n > 1 else 0.0),
            "fp_tan_thr": np.divide(inter, union, out=np.zeros(n), where=union > 0), "fp_nbits": bits.sum(axis=1)}


def _analog_columns(tanimoto, analog_sims, analog_np, sim_power: float) -> dict:
    """Top-3 mean pads with zeros (as lib_top3); with no (NP) analog the NP rank is n for every candidate."""
    n = tanimoto.shape[0]
    np_mask = np.asarray(analog_np, bool)
    if tanimoto.shape[1] == 0:
        zeros = np.zeros(n)
        return {"analog_top3": zeros, "analog_logsum": zeros, "analog_n05": zeros, "analog_np": zeros,
                "analog_np_rank": np.full(n, float(n))}
    sims = np.asarray(analog_sims, np.float64)
    weighted = tanimoto * (sims ** sim_power)[None, :]
    top3 = -np.sort(-weighted, axis=1)[:, :3]
    np_score = weighted[:, np_mask].max(axis=1) if np_mask.any() else np.zeros(n)
    return {"analog_top3": top3.sum(axis=1) / 3.0, "analog_logsum": np.log1p(weighted.sum(axis=1)),
            "analog_n05": ((tanimoto > ANALOG_PAIR_MIN) & (sims > ANALOG_PAIR_MIN)[None, :]).sum(axis=1).astype(np.float64),
            "analog_np": np_score, "analog_np_rank": _rank(np_score) if np_mask.any() else np.full(n, float(n))}


def ev2_columns(smiles, spectra, fp_bits_packed, z, fp_raw, tanimoto, analog_sims, analog_np, mass_error,
                sim_power: float) -> dict:
    """Columns of `ranker_features.EV2_FEATURES` except the two interactions (made in candidate_features)."""
    n = len(smiles)
    if n == 0:
        return {}
    out = _formula_columns(smiles, spectra)
    out.update(_fp_columns(n, fp_bits_packed, z, fp_raw))
    out.update(_analog_columns(np.asarray(tanimoto, np.float64).reshape(n, -1), analog_sims, analog_np, sim_power))
    error = np.asarray(mass_error, np.float64)
    out["mass_error_rank"] = _rank(-error)
    out["n_query_peaks"] = np.full(n, float(np.mean([len(s[0]) for s in spectra])) if spectra else 0.0)
    return out


def interaction_columns(analog: np.ndarray, frag_z: np.ndarray | None, fp_z: np.ndarray) -> dict:
    analog_z = channel2.standardize(np.asarray(analog, np.float64))
    frag = np.zeros(len(fp_z)) if frag_z is None else np.asarray(frag_z, np.float64)
    return {"analog_x_fz": analog_z * fp_z, "frag_x_fz": frag * fp_z}
