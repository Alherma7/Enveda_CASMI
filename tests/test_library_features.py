import numpy as np
import pytest

from src import library_features, ranker_features
from src.ranker_features import LIBAGG_FEATURES


def _inputs(fp=(3.0, 1.0, 2.0)):
    lib = np.array([0.9, 0.5, 0.0])
    per_spectrum = np.array([[0.9, 0.8, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0]])
    same_adduct = np.array([0.9, 0.0, 0.0])
    analog = np.array([0.1, 0.7, 0.2])
    tan0 = np.array([1.0, 0.0, 0.3])
    return lib, per_spectrum, same_adduct, None if fp is None else np.array(fp), analog, tan0


def test_names_and_order():
    out = library_features.libagg_columns(*_inputs())
    assert tuple(out) == LIBAGG_FEATURES
    assert len(LIBAGG_FEATURES) == 10


def test_values():
    out = library_features.libagg_columns(*_inputs())
    assert np.allclose(out["lib_mean"], [1.7 / 3, 0.5 / 3, 0.0])
    assert np.allclose(out["lib_top3"], [1.7 / 3, 0.5 / 3, 0.0])
    assert np.allclose(out["lib_nspec"], np.log1p([2 / 3, 1 / 3, 0.0]))
    assert np.allclose(out["lib_same_adduct"], [0.9, 0.0, 0.0])
    assert np.allclose(out["lib_rank"], [1.0, 2 / 3, 0.0])      # 1 - (rank-1)/n, 0 where lib = 0
    assert np.allclose(out["lib_gap"], [0.0, -0.4, -0.9])
    # fp ranks: [1, 3, 2] -> normalised (rank-1)/(n-1) = [0, 1, 0.5]
    assert np.allclose(out["lib_x_fz"], [0.9, 0.0, 0.0])
    assert np.allclose(out["agree_lib"], 1.0)                   # library-best = candidate 0, FPNet-best too
    assert np.allclose(out["agree_analog"], 0.0)                # analog-best = candidate 1, FPNet-worst
    assert np.allclose(out["tan_zero_shift"], [1.0, 0.0, 0.3])


def test_single_spectrum_pads_top3_with_zeros():
    lib, ps, sa, fp, analog, tan0 = _inputs()
    out = library_features.libagg_columns(lib, ps[:, :1], sa, fp, analog, tan0)
    assert np.allclose(out["lib_top3"], [0.3, 0.0, 0.0])
    assert np.allclose(out["lib_nspec"], np.log1p([1.0, 0.0, 0.0]))


def test_without_fpnet_and_without_hits():
    lib, ps, sa, _fp, analog, tan0 = _inputs(fp=None)
    out = library_features.libagg_columns(lib, ps, sa, None, analog, tan0)
    for name in ("lib_x_fz", "agree_lib", "agree_analog"):
        assert np.all(out[name] == 0.0)
    out = library_features.libagg_columns(np.zeros(3), np.zeros((3, 2)), np.zeros(3), np.array([1.0, 2.0, 3.0]),
                                          np.zeros(3), np.zeros(3))
    assert all(np.isfinite(v).all() for v in out.values())
    assert np.all(out["agree_lib"] == 0.0) and np.all(out["lib_rank"] == 0.0)


def test_single_candidate():
    out = library_features.libagg_columns(np.array([0.5]), np.array([[0.5]]), np.array([0.5]), np.array([1.0]),
                                          np.array([0.0]), np.array([0.0]))
    assert out["lib_rank"][0] == 1.0 and out["lib_x_fz"][0] == pytest.approx(0.5)


def test_isdb_columns_keep_uncovered_candidates_at_zero():
    out = library_features.isdb_columns(np.array([0.2, np.nan, 0.6, 0.4]))
    assert list(out) == list(ranker_features.ISDB_FEATURES)
    assert out["isdb_covered"].tolist() == [1.0, 0.0, 1.0, 1.0] and out["isdb_score"].tolist() == [0.2, 0.0, 0.6, 0.4]
    assert np.allclose(out["isdb_rank"], [1 / 3, 0.0, 1.0, 2 / 3]) and np.allclose(out["isdb_gap"], [-0.4, 0.0, 0.0, -0.2])
    assert out["isdb_z"][1] == 0.0 and out["isdb_z"][2] > out["isdb_z"][3] > out["isdb_z"][0]
    assert np.allclose(out["isdb_cov_share"], 0.75)
    empty = library_features.isdb_columns(np.array([np.nan, np.nan]))
    assert all((values == 0).all() for values in empty.values())
