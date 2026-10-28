import numpy as np
import pandas as pd

from src import config
from src import propagation as tp

PROTON = config.ADDUCTS["[M+H]+"][2]


def _fp(*bits):
    dense = np.zeros(2048, dtype=np.uint8)
    dense[list(bits)] = 1
    return np.packbits(dense)


def _rows(mass, peaks, label0, n=1):
    """n [M+H]+ rows of one molecule with the given fragment peaks (equal intensities)."""
    mz = np.asarray(peaks, dtype=np.float64)
    return pd.DataFrame({"precursor_mz": [mass + PROTON] * n, "adduct": ["[M+H]+"] * n,
                         "ms2_mzs": [mz] * n, "ms2_normalized_intensities": [np.ones(len(mz))] * n},
                        index=range(label0, label0 + n))


def test_representative_row_takes_the_richest_valid_row():
    rows = pd.concat([_rows(300.0, [50.0, 60.0], 0), _rows(300.0, [50.0, 60.0, 70.0], 1)])
    rows.loc[2] = [300.0, "[XYZ]", np.array([1.0, 2.0, 3.0, 4.0]), np.ones(4)]  # more peaks, unknown adduct
    assert tp.representative_row(rows) == 1


def test_index_holds_molecule_ids_and_no_fingerprints():
    index = tp.build_index({"B": _rows(310.0, [50.0], 0), "A": _rows(300.0, [50.0], 1)})
    assert index.inchikey14.tolist() == ["A", "B"]  # neutral-mass order
    assert index.fingerprints.shape[0] == 0


def test_neighbours_apply_the_floor_and_drop_self():
    members = {"A": _rows(300.0, [50.0, 60.0, 70.0], 0),
               "B": _rows(300.0, [50.0, 60.0, 70.0], 1),  # same spectrum: similarity 1
               "C": _rows(300.0, [91.0, 92.0, 93.0], 2)}  # no shared peak, even shifted (same mass)
    out = tp.neighbours(members)
    assert [n.molecule for n in out["A"]] == ["B"]
    assert out["A"][0].sim > 0.99
    assert out["C"] == []


def test_neighbours_respect_the_mass_window():
    members = {"A": _rows(300.0, [50.0, 60.0], 0), "B": _rows(600.0, [50.0, 60.0], 1)}
    assert tp.neighbours(members, window_da=200.0)["A"] == []
    assert [n.molecule for n in tp.neighbours(members, window_da=400.0)["A"]] == ["B"]


def test_softmax_top_renormalises_over_k_and_sharpens_with_low_tau():
    top, p = tp.softmax_top(np.array([0.0, 3.0, 1.0, 2.0]), k=2, tau=1.0)
    assert top.tolist() == [1, 3]
    assert np.isclose(p.sum(), 1.0) and p[0] > p[1]
    _, sharp = tp.softmax_top(np.array([0.0, 3.0, 1.0, 2.0]), k=2, tau=0.1)
    assert sharp[0] > p[0]


def test_term_is_max_over_anchors_of_sim_times_expected_tanimoto():
    cands = np.stack([_fp(1, 2), _fp(3, 4)])
    anchors = [(0.8, np.stack([_fp(1, 2), _fp(3, 4)]), np.array([0.75, 0.25])),
               (0.5, np.stack([_fp(3, 4)]), np.array([1.0]))]
    t = tp.term(cands, anchors)
    assert np.allclose(t, [0.8 * 0.75, max(0.8 * 0.25, 0.5)])
    assert np.allclose(tp.term(cands, []), 0.0)


def test_nap_sigmoid_is_centred_at_0_6():
    assert np.isclose(tp.nap_sigmoid(0.6), 0.5)
    assert tp.nap_sigmoid(0.9) > 0.9 and tp.nap_sigmoid(0.3) < 0.1


def test_term_nap_sums_anchors_and_takes_the_best_candidate_of_each():
    cands = np.stack([_fp(1, 2), _fp(3, 4)])
    anchors = [(0.8, np.stack([_fp(9), _fp(1, 2)])), (0.5, np.stack([_fp(1, 2)]))]
    t = tp.term_nap(cands, anchors)
    expected0 = tp.nap_sigmoid(0.8 * 1.0) + tp.nap_sigmoid(0.5 * 1.0)
    expected1 = tp.nap_sigmoid(0.0) + tp.nap_sigmoid(0.0)
    assert np.allclose(t, [expected0, expected1])
    assert np.allclose(tp.term_nap(cands, []), 0.0)


def test_has_relative_uses_true_fingerprints_and_threshold():
    truth = {"A": _fp(1, 2, 3), "B": _fp(1, 2, 3, 4), "C": _fp(9)}
    near = [tp.Neighbour("B", 0.9)]
    assert tp.has_relative(near, truth, "A", threshold=0.7) is True  # Tanimoto 0.75
    assert tp.has_relative(near, truth, "A", threshold=0.8) is False
    assert tp.has_relative([tp.Neighbour("C", 0.9)], truth, "A") is False
    assert tp.has_relative(near, truth, "Z") is None


def test_rerank_lifts_the_candidate_that_resembles_a_confident_neighbour():
    members = pd.concat([_rows(300.0, [50.0, 60.0, 70.0], 0).assign(molecule_id="A"),
                         _rows(300.0, [50.0, 60.0, 70.0], 1).assign(molecule_id="B"),
                         _rows(300.0, [91.0, 92.0, 93.0], 2).assign(molecule_id="C")])
    fps = {"x": _fp(1, 2), "y": _fp(3, 4), "z": _fp(3, 4, 5), "w": _fp(9)}
    scored = {"A": (np.array(["x", "y"], dtype=object), np.array([1.0, 0.9]), np.array([0.0, 0.0])),
              "B": (np.array(["z", "w"], dtype=object), np.array([5.0, 0.0]), np.array([0.0, 0.0])),  # sure of z
              "C": (np.array(["x", "y"], dtype=object), np.array([1.0, 0.9]), np.array([0.0, 0.0]))}  # no neighbour
    lookup = lambda keys: np.stack([fps[k] for k in keys])  # noqa: E731
    out, stats = tp.rerank(members, scored, lookup, tp.PropagationParams(form="M", u=4.0))
    assert out["A"] == ["y", "x"]  # y resembles B's confident answer z
    assert out["C"] == ["x", "y"]  # untouched
    assert stats["top1_changed"] >= 1
    out_n, _ = tp.rerank(members, scored, lookup, tp.PropagationParams(form="N", u=4.0, top_k=10))
    assert out_n["A"] == ["y", "x"]


def test_propagation_params_reject_unknown_forms():
    import pytest

    with pytest.raises(ValueError):
        tp.PropagationParams(form="X")


def test_rerank_gives_no_boost_to_a_neighbours_own_answer():
    members = pd.concat([_rows(300.0, [50.0, 60.0, 70.0], 0).assign(molecule_id="A"),
                         _rows(300.0, [50.0, 60.0, 70.0], 1).assign(molecule_id="B")])
    fps = {"x": _fp(1, 2), "z": _fp(3, 4, 5), "w": _fp(9)}
    scored = {"A": (np.array(["x", "z"], dtype=object), np.array([1.0, 0.9]), np.array([0.0, 0.0])),
              "B": (np.array(["z", "w"], dtype=object), np.array([5.0, 0.0]), np.array([0.0, 0.0]))}  # sure of z
    lookup = lambda keys: np.stack([fps[k] for k in keys])  # noqa: E731
    out, _ = tp.rerank(members, scored, lookup, tp.PropagationParams(form="M", u=4.0))
    assert out["A"] == ["x", "z"]  # z is B's answer itself: a different molecule_id cannot be z too


def test_propagation_params_default_top_k_depends_on_the_form():
    assert tp.PropagationParams(form="M").top_k == 5
    assert tp.PropagationParams(form="N").top_k == 10
