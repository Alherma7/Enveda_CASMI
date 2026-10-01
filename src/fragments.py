"""MetFrag-lite fragmentation with parsimony (evidence-ranker spec, Section 3.2): neutral fragment masses from one
and two bond cuts of a candidate structure, and how much of a query spectrum they explain. Own implementation;
parameters fixed from the forum's held-out ablation (2026-09-30), never tuned on our data."""
from functools import lru_cache

import numpy as np
from numba import njit
from rdkit import Chem, RDLogger

from src import config, similarity

RDLogger.DisableLog("rdApp.*")
H_MASS = 1.00782503207
TWO_CUT_WEIGHT = 0.6
TOL_DA = 0.005
TOP_PEAKS = 30
MAX_BONDS_FOR_PAIRS = 150
POS_SHIFTS = np.arange(-2, 4, dtype=np.float64)   # hydrogens added to the neutral fragment (+1 = protonated)
NEG_SHIFTS = np.arange(-3, 3, dtype=np.float64)   # -1 = deprotonated
_EMPTY = (np.zeros(0, np.float64), np.zeros(0, np.int8))


@njit(cache=True)
def _label(n, ptr, nbr, bond, cut1, cut2, label, stack):
    for a in range(n):
        label[a] = -1
    comp = 0
    for s in range(n):
        if label[s] >= 0:
            continue
        label[s] = comp
        stack[0] = s
        top = 1
        while top > 0:
            top -= 1
            a = stack[top]
            for p in range(ptr[a], ptr[a + 1]):
                b = bond[p]
                if b == cut1 or b == cut2:
                    continue
                v = nbr[p]
                if label[v] < 0:
                    label[v] = comp
                    stack[top] = v
                    top += 1
        comp += 1
    return comp


@njit(cache=True)
def _enumerate(n, atom_mass, ptr, nbr, bond, n_bonds, pairs):
    label = np.empty(n, np.int64)
    stack = np.empty(n, np.int64)
    sums = np.empty(n, np.float64)
    out_m = [0.0]
    out_c = [0]
    out_m.pop()
    out_c.pop()
    for i in range(n_bonds):
        for j in range(i, n_bonds if pairs else i + 1):
            cut2 = -1 if j == i else j
            k = _label(n, ptr, nbr, bond, i, cut2, label, stack)
            if k < 2:
                continue
            for c in range(k):
                sums[c] = 0.0
            for a in range(n):
                sums[label[a]] += atom_mass[a]
            for c in range(k):
                out_m.append(sums[c])
                out_c.append(1 if j == i else 2)
    return np.array(out_m), np.array(out_c)


def fragment_masses(smiles: str) -> tuple[np.ndarray, np.ndarray]:
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or mol.GetNumBonds() == 0:
        return _EMPTY
    table = Chem.GetPeriodicTable()
    n = mol.GetNumAtoms()
    atom_mass = np.array([table.GetMostCommonIsotopeMass(a.GetAtomicNum()) + a.GetTotalNumHs() * H_MASS
                          for a in mol.GetAtoms()], dtype=np.float64)
    ends = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    adj = [[] for _ in range(n)]
    for k, (a, b) in enumerate(ends):
        adj[a].append((b, k))
        adj[b].append((a, k))
    ptr = np.zeros(n + 1, np.int64)
    ptr[1:] = np.cumsum([len(x) for x in adj])
    nbr = np.array([v for x in adj for v, _ in x], np.int64)
    bond = np.array([k for x in adj for _, k in x], np.int64)
    masses, cuts = _enumerate(n, atom_mass, ptr, nbr, bond, len(ends), len(ends) <= MAX_BONDS_FOR_PAIRS)
    if len(masses) == 0:
        return _EMPTY
    key = np.round(masses, 5)
    order = np.lexsort((cuts, key))            # by mass, minimal cut first
    key, cuts = key[order], cuts[order]
    first = np.r_[True, key[1:] != key[:-1]]
    return key[first], cuts[first].astype(np.int8)


@lru_cache(maxsize=50_000)
def cached_fragment_masses(smiles: str) -> tuple[np.ndarray, np.ndarray]:
    return fragment_masses(smiles)


def query_spectra(rows) -> list:
    """Per query spectrum: the top-30 cleaned peaks (precursor+2 Da strip, linear intensities summing to 1) and
    whether it is positive mode; spectra with no peak left are dropped."""
    out = []
    for mz, it, prec, mode in zip(rows["ms2_mzs"], rows["ms2_normalized_intensities"], rows["precursor_mz"],
                                  rows["ionization_mode"]):
        clean_mz, clean_it = similarity.clean_spectrum(np.asarray(mz, float), np.asarray(it, float), precursor_mz=prec,
                                                       max_peaks=TOP_PEAKS, intensity_power=1.0, entropy_weight=False)
        if len(clean_mz):
            out.append((clean_mz, clean_it / clean_it.sum(), mode == "positive"))
    return out


def _ions(masses, cuts, positive):
    shifts = POS_SHIFTS if positive else NEG_SHIFTS
    carrier = -config.ELECTRON_MASS if positive else config.ELECTRON_MASS
    ions = (masses[:, None] + shifts[None, :] * H_MASS + carrier).ravel()
    weight = np.repeat(np.where(cuts == 1, 1.0, TWO_CUT_WEIGHT), len(shifts))
    order = np.argsort(ions, kind="stable")
    return ions[order], weight[order]


def explained(masses, cuts, spectra) -> tuple[float, float]:
    """Mean over spectra of the explained intensity (best ion within TOL_DA per peak, weight 1 for one-cut and
    TWO_CUT_WEIGHT for two-cut fragments) and of the number of explained peaks; (0, 0) without masses or spectra."""
    if len(masses) == 0 or not spectra:
        return 0.0, 0.0
    tables = {}
    scores, counts = [], []
    for mz, inten, positive in spectra:
        if positive not in tables:
            tables[positive] = _ions(np.asarray(masses, float), np.asarray(cuts), positive)
        ions, weight = tables[positive]
        lo = np.searchsorted(ions, mz - TOL_DA, "left")
        hi = np.searchsorted(ions, mz + TOL_DA, "right")
        best = np.array([weight[a:b].max() if b > a else 0.0 for a, b in zip(lo, hi)])
        scores.append(float((best * inten).sum()))
        counts.append(float((best > 0).sum()))
    return float(np.mean(scores)), float(np.mean(counts))
