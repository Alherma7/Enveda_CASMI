import time

import numpy as np
import pytest

from src import fragments

C, O = 12.0, 15.99491461957
H = fragments.H_MASS


def _as_set(masses, cuts):
    return {(round(float(m), 4), int(c)) for m, c in zip(masses, cuts)}


def test_ethanol_fragments_one_and_two_cuts():
    m, c = fragments.fragment_masses("CCO")
    got = _as_set(m, c)
    ch3, ch2, oh = C + 3 * H, C + 2 * H, O + H
    assert (round(ch3, 4), 1) in got and (round(ch2 + oh, 4), 1) in got   # C-C cut
    assert (round(ch3 + ch2, 4), 1) in got and (round(oh, 4), 1) in got   # C-O cut
    assert (round(ch2, 4), 2) in got                                      # only both cuts free the middle CH2
    assert len(got) == 5


def test_ring_bond_needs_two_cuts():
    m, c = fragments.fragment_masses("C1CC1")  # cyclopropane: no single cut disconnects it
    assert set(c.tolist()) == {2}
    assert np.allclose(sorted(m), sorted([C + 2 * H, 2 * (C + 2 * H)]), atol=1e-4)


def test_unparsable_and_single_atom_give_empty():
    for smi in ("not a smiles", "C"):
        m, c = fragments.fragment_masses(smi)
        assert len(m) == 0 and len(c) == 0


def test_min_cut_count_kept_when_a_fragment_has_both():
    m, c = fragments.fragment_masses("CCCO")
    by_mass = {}
    for mass, cut in zip(m, c):
        by_mass.setdefault(round(float(mass), 4), set()).add(int(cut))
    assert all(len(v) == 1 for v in by_mass.values())  # one entry per mass, the minimal cut count


def test_speed_on_natural_product_sized_molecules():
    smiles = ["CC(C)=CCC/C(C)=C/CO", "COc1cc(/C=C/C(=O)O)ccc1O",
              "OC[C@H]1O[C@@H](Oc2cc(O)c3c(c2)O[C@H](c2ccc(O)c(O)c2)[C@@H](O)C3)[C@H](O)[C@@H](O)[C@@H]1O"] * 20
    fragments.fragment_masses(smiles[0])  # numba compile
    t0 = time.perf_counter()
    for s in smiles:
        fragments.fragment_masses(s)
    assert (time.perf_counter() - t0) / len(smiles) < 0.005


import pandas as pd

E = 0.00054857990


def test_explained_counts_weighted_intensity():
    masses, cuts = np.array([100.0, 150.0]), np.array([1, 2], np.int8)
    mz = np.array([100.0 + H - E, 150.0 + H - E, 300.0])       # protonated one-cut, protonated two-cut, unexplained
    inten = np.array([0.5, 0.3, 0.2])
    score, n = fragments.explained(masses, cuts, [(mz, inten, True)])
    assert score == pytest.approx(0.5 * 1.0 + 0.3 * 0.6)
    assert n == 2


def test_negative_mode_uses_deprotonation():
    masses, cuts = np.array([100.0]), np.array([1], np.int8)
    score, _ = fragments.explained(masses, cuts, [(np.array([100.0 - H + E]), np.array([1.0]), False)])
    assert score == pytest.approx(1.0)
    score, _ = fragments.explained(masses, cuts, [(np.array([57.0]), np.array([1.0]), False)])
    assert score == 0.0  # a peak away from every ion scores 0


def test_empty_inputs_score_zero():
    assert fragments.explained(np.zeros(0), np.zeros(0, np.int8), [(np.array([1.0]), np.array([1.0]), True)]) == (0.0, 0.0)
    assert fragments.explained(np.array([1.0]), np.array([1], np.int8), []) == (0.0, 0.0)


def test_query_spectra_cleans_and_keeps_polarity():
    rows = pd.DataFrame({"ms2_mzs": [np.array([50.0, 60.0, 500.0]), np.array([], float)],
                         "ms2_normalized_intensities": [np.array([1.0, 0.5, 0.9]), np.array([], float)],
                         "precursor_mz": [101.0, 101.0], "ionization_mode": ["negative", "positive"]})
    out = fragments.query_spectra(rows)
    assert len(out) == 1                                   # the empty spectrum is dropped
    mz, inten, positive = out[0]
    assert positive is False and 500.0 not in mz           # precursor + 2 Da strip
    assert inten.sum() == pytest.approx(1.0)
