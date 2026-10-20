import dataclasses

import numpy as np

from src import channel2, config, evidence2, ranker_features
from src.channel2 import CandidateArrays

H, C, O = evidence2.H_MASS, 12.0, 15.99491461957
ETHANOL = (("C", 2), ("H", 6), ("O", 1))
PARAMS = channel2.Channel2Params(sim_power=1.0, w=16.0, v=4.0, gate_tau=0.8)


def test_element_counts_include_implicit_hydrogens():
    assert evidence2.element_counts("CCO") == ETHANOL
    assert evidence2.element_counts("not a smiles") == ()


def test_subformula_positive_and_negative_peaks():
    c2h5_plus = 2 * C + 5 * H - config.ELECTRON_MASS
    pos = (np.array([c2h5_plus, 100.0]), np.array([0.7, 0.3]), True)
    assert evidence2.subformula_explained(ETHANOL, [pos]) == (0.7, 1.0, 0.5)
    c2h5o_minus = 2 * C + 5 * H + O + config.ELECTRON_MASS
    neg = (np.array([c2h5o_minus]), np.array([1.0]), False)
    assert evidence2.subformula_explained(ETHANOL, [neg]) == (1.0, 1.0, 1.0)
    # seven hydrogens = protonated ethanol is allowed (n_H + 1), eight is not
    over = (np.array([2 * C + 7 * H + O - config.ELECTRON_MASS, 2 * C + 8 * H + O - config.ELECTRON_MASS]),
            np.array([0.5, 0.5]), True)
    assert evidence2.subformula_explained(ETHANOL, [over]) == (0.5, 1.0, 0.5)


def test_subformula_none_without_formula_spectra_or_over_the_cap():
    pos = (np.array([29.0]), np.array([1.0]), True)
    assert evidence2.subformula_explained((), [pos]) is None
    assert evidence2.subformula_explained(ETHANOL, []) is None
    huge = (("C", 99), ("N", 99), ("O", 99), ("S", 99))
    assert evidence2.subformula_explained(huge, [pos]) is None


def test_formula_columns_share_and_top():
    pos = (np.array([2 * C + 5 * H - config.ELECTRON_MASS]), np.array([1.0]), True)
    out = evidence2._formula_columns(np.array(["CCO", "OCC", "C"], dtype=object), [pos])
    assert out["sub_explained"].tolist() == [1.0, 1.0, 0.0]
    assert np.allclose(out["formula_share"], [2 / 3, 2 / 3, 1 / 3])
    assert out["n_formulas"].tolist() == [2.0] * 3
    assert out["formula_is_top"].tolist() == [1.0, 1.0, 0.0]
    assert out["n_heavy"].tolist() == [3.0, 3.0, 1.0]


def test_fp_columns_softmax_threshold_and_missing_logits():
    z = np.array([4.0, -4.0, 0.5, -0.5, 3.0, -3.0, 2.0, -2.0])
    bits = np.packbits(np.array([[1, 0, 1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1, 0, 1], [1, 1, 1, 1, 0, 0, 0, 0]],
                                dtype=np.uint8), axis=1)
    fp_raw = np.array([2.0, -2.0, 0.0])
    out = evidence2._fp_columns(3, bits, z, fp_raw)
    assert np.isclose(out["fp_softmax"].sum(), 1.0) and out["fp_softmax"].argmax() == 0
    std = channel2.standardize(fp_raw)
    assert np.allclose(out["fp_top2_gap"], std[0] - std[2])
    assert np.allclose(out["fp_tan_thr"], [1.0, 0.0, 2 / 6]) and out["fp_nbits"].tolist() == [4.0, 4.0, 4.0]
    none = evidence2._fp_columns(3, bits, None, None)
    assert none["fp_softmax"].tolist() == [0.0, 0.0, 0.0] and set(none) == set(out)


def test_bernoulli_likelihood_is_fz_plus_a_constant():
    """Why there is no likelihood column: it ranks exactly as f . z."""
    rng = np.random.default_rng(0)
    z, bits = rng.normal(size=16), rng.integers(0, 2, size=(5, 16)).astype(float)
    p = 1 / (1 + np.exp(-z))
    loglik = bits @ np.log(p) + (1 - bits) @ np.log(1 - p)
    assert np.allclose(loglik - bits @ z, np.log(1 - p).sum())


def test_analog_columns_np_only_and_counts():
    tan = np.array([[0.9, 0.6], [0.2, 0.0]])
    out = evidence2._analog_columns(tan, np.array([0.8, 0.5]), np.array([False, True]), 1.0)
    assert np.allclose(out["analog_np"], [0.3, 0.0])
    assert out["analog_n05"].tolist() == [1.0, 0.0]  # second analog's similarity is not above 0.5
    assert np.allclose(out["analog_top3"], [(0.72 + 0.3) / 3, 0.16 / 3])  # padded with zeros, as lib_top3
    empty = evidence2._analog_columns(np.zeros((2, 0)), np.zeros(0), np.zeros(0, bool), 1.0)
    assert empty["analog_np_rank"].tolist() == [2.0, 2.0]
    no_np = evidence2._analog_columns(tan, np.array([0.8, 0.5]), np.array([False, False]), 1.0)
    assert no_np["analog_np_rank"].tolist() == [2.0, 2.0]


def test_ev2_block_is_appended_after_the_library_free_base_with_interactions():
    arrays = CandidateArrays(keys=np.array(["A", "B"], dtype=object), lib=np.zeros(2),
                             tanimoto=np.array([[0.5], [0.1]]), analog_sims=np.array([0.8]), fp=np.array([1.0, 3.0]),
                             mass_error=np.array([0.001, 0.0]))
    pos = (np.array([2 * C + 5 * H - config.ELECTRON_MASS]), np.array([1.0]), True)
    z = np.zeros(8)
    bits = np.packbits(np.ones((2, 8), dtype=np.uint8), axis=1)
    arrays = dataclasses.replace(arrays, ev2=evidence2.ev2_columns(
        np.array(["CCO", "C"], dtype=object), [pos], bits, z, arrays.fp, arrays.tanimoto, arrays.analog_sims,
        np.array([True]), arrays.mass_error, 1.0))
    out = ranker_features.candidate_features(arrays, 300.0, 1, PARAMS)
    assert list(out.columns) == list(ranker_features.FEATURES + ranker_features.EV2_FEATURES)
    assert np.isfinite(out.to_numpy()).all()
    assert out["mass_error_rank"].tolist() == [2.0, 1.0]
    assert np.allclose(out["analog_x_fz"], channel2.standardize(np.array([0.4, 0.08])) * out["fp_z"])
    assert out["frag_x_fz"].tolist() == [0.0, 0.0]  # no evidence block: frag_z missing
    assert evidence2.ev2_columns(np.array([], dtype=object), [pos], None, None, None, np.zeros((0, 1)),
                                 np.array([0.8]), np.array([True]), np.zeros(0), 1.0) == {}
