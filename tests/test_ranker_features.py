import pytest
import dataclasses

import numpy as np

from src import channel2, ranker_features
from src.channel2 import CandidateArrays

PARAMS = channel2.Channel2Params(sim_power=1.0, w=16.0, v=4.0, gate_tau=0.8)


def _arrays(fp=(1.0, 3.0, 2.0)):
    return CandidateArrays(
        keys=np.array(["A", "B", "C"], dtype=object),
        lib=np.array([0.0, 0.9, 0.0]),
        tanimoto=np.array([[0.5, 0.2], [0.1, 0.9], [0.0, 0.0]]),
        analog_sims=np.array([0.8, 0.5]),
        fp=None if fp is None else np.array(fp),
        mass_error=np.array([0.001, 0.002, 0.0]),
    )


def test_columns_order_and_dtype():
    out = ranker_features.candidate_features(_arrays(), 300.0, 3, PARAMS)
    assert list(out.columns) == list(ranker_features.FEATURES)
    assert len(ranker_features.FEATURES) == 16
    assert (out.dtypes == np.float32).all()
    assert np.isfinite(out.to_numpy()).all()


def test_values():
    out = ranker_features.candidate_features(_arrays(), 300.0, 3, PARAMS)
    assert np.allclose(out["analog_score"], [0.4, 0.45, 0.0])
    assert np.allclose(out["best_analog_tanimoto"], [0.5, 0.9, 0.0])
    assert np.allclose(out["sim_of_best_tanimoto_analog"], [0.8, 0.5, 0.0])
    assert out["fp_rank"].tolist() == [3.0, 1.0, 2.0]
    assert np.allclose(out["fp_gap_to_max"], [2.0, 0.0, 1.0])
    assert np.allclose(out["analog_gap_to_max"], [0.05, 0.0, 0.45])
    assert np.allclose(out["mass_error_ppm"], np.array([0.001, 0.002, 0.0]) / 300.0 * 1e6, rtol=1e-6)
    assert out["n_candidates"].tolist() == [3.0] * 3 and out["n_spectra"].tolist() == [3.0] * 3
    assert np.allclose(out["max_analog_sim"], 0.8) and np.allclose(out["max_lib"], 0.9)


def test_formula_score_is_the_shipped_formula_without_the_gate():
    arrays = _arrays()
    out = ranker_features.candidate_features(arrays, 300.0, 3, PARAMS)
    analog = np.array([0.4, 0.45, 0.0])
    ungated = dataclasses.replace(PARAMS, gate_tau=float("inf"))
    expected = channel2.combined_score(arrays.lib, analog, ungated, channel2.standardize(arrays.fp))
    assert np.allclose(out["formula_score"], expected, rtol=1e-6)


def test_missing_fpnet_logits():
    arrays = _arrays(fp=None)
    out = ranker_features.candidate_features(arrays, 300.0, 1, PARAMS)
    assert out["fp_raw"].tolist() == [0.0] * 3 and out["fp_z"].tolist() == [0.0] * 3
    assert out["fp_rank"].tolist() == [3.0] * 3 and out["fp_gap_to_max"].tolist() == [0.0] * 3
    expected = channel2.combined_score(arrays.lib, np.array([0.4, 0.45, 0.0]),
                                       dataclasses.replace(PARAMS, gate_tau=float("inf")), None)
    assert np.allclose(out["formula_score"], expected, rtol=1e-6)


def test_no_analogs_gives_zeros():
    arrays = dataclasses.replace(_arrays(), tanimoto=np.zeros((3, 0)), analog_sims=np.zeros(0))
    out = ranker_features.candidate_features(arrays, 300.0, 2, PARAMS)
    for col in ("analog_score", "best_analog_tanimoto", "sim_of_best_tanimoto_analog", "analog_gap_to_max", "max_analog_sim"):
        assert out[col].tolist() == [0.0] * 3


def test_single_and_empty_candidate_lists():
    one = CandidateArrays(np.array(["A"], dtype=object), np.array([0.0]), np.array([[0.3]]), np.array([0.5]),
                          np.array([2.0]), np.array([0.0]))
    out = ranker_features.candidate_features(one, 300.0, 1, PARAMS)
    assert out["fp_z"].tolist() == [0.0] and out["fp_rank"].tolist() == [1.0]
    empty = CandidateArrays(np.array([], dtype=object), np.zeros(0), np.zeros((0, 2)), np.array([0.5, 0.4]),
                            None, np.zeros(0))
    out = ranker_features.candidate_features(empty, 300.0, 1, PARAMS)
    assert out.shape == (0, 16) and list(out.columns) == list(ranker_features.FEATURES)


def test_libagg_block_is_appended_after_the_base_features():
    arrays = _arrays()
    arrays.libagg = {"per_spectrum": np.array([[0.0], [0.9], [0.0]]), "same_adduct": np.array([0.0, 0.9, 0.0]),
                     "tan_zero_shift": np.zeros(3)}
    out = ranker_features.candidate_features(arrays, 300.0, 1, PARAMS)
    assert list(out.columns) == list(ranker_features.FEATURES) + list(ranker_features.LIBAGG_FEATURES)
    assert out["lib_mean"].tolist() == pytest.approx([0.0, 0.9, 0.0])
    assert (out.dtypes == np.float32).all()
