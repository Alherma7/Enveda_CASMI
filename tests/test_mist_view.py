import numpy as np

from src import mist_view

H = 1.00782503207
E = 0.00054858
# glucose C6H12O6; peaks at the [M+H]+ masses of the whole molecule and of two water losses
C, O = 12.0, 15.99491461956
M = lambda c, h, o: c * C + h * H + o * O  # noqa: E731
PRECURSOR = M(6, 12, 6) + H - E
MZ = np.array([PRECURSOR, M(6, 10, 5) + H - E, M(6, 8, 4) + H - E, 150.5])
INTENSITY = np.array([0.4, 1.0, 0.6, 0.9])


def test_annotate_assigns_subformulas_and_drops_unexplained_peaks():
    tree = mist_view.annotate(MZ, INTENSITY, PRECURSOR, "[M+H]+", "C6H12O6")
    assert tree is not None and tree["cand_form"] == "C6H12O6" and tree["cand_ion"] == "[M+H]+"
    formulas = set(tree["output_tbl"]["formula"])
    assert {"C6H12O6", "C6H10O5", "C6H8O4"} <= formulas
    assert not any(abs(mz - 150.5) < 0.01 for mz in tree["output_tbl"]["mz"])


def test_annotate_maps_our_adduct_names_to_mist_ions():
    nh4 = 14.0030740048 + 4 * H - E  # [M+NH4]+ = M + N + 4H - e
    mz = np.array([M(6, 12, 6) + nh4, M(6, 10, 5) + nh4])
    tree = mist_view.annotate(mz, np.array([0.5, 1.0]), M(6, 12, 6) + nh4, "[M+NH4]+", "C6H12O6")
    assert tree is not None and tree["cand_ion"] == "[M+H3N+H]+"
    assert "C6H10O5" in set(tree["output_tbl"]["formula"])


def test_annotate_rejects_negative_mode_unknown_elements_and_empty_input():
    assert mist_view.annotate(MZ, INTENSITY, PRECURSOR, "[M-H]-", "C6H12O6") is None
    assert mist_view.annotate(MZ, INTENSITY, PRECURSOR, "[M+H]+", "C6H12O6Hg") is None
    assert mist_view.annotate(MZ, INTENSITY, PRECURSOR, "[M+H]+", "") is None
    assert mist_view.annotate(np.array([]), np.array([]), PRECURSOR, "[M+H]+", "C6H12O6") is None
    assert mist_view.annotate(MZ + 500.0, INTENSITY, PRECURSOR, "[M+H]+", "C6H12O6") is None  # all above precursor + 1


def test_featurize_appends_the_root_formula_as_cls_row():
    tree = mist_view.annotate(MZ, INTENSITY, PRECURSOR, "[M+H]+", "C6H12O6")
    item = mist_view.featurize(tree)
    n = len(tree["output_tbl"]["formula"])
    assert item["form_vec"].shape == (n + 1, 18)
    assert item["peak_type"][-1] == 3 and (item["peak_type"][:-1] == 0).all()
    assert item["frag_intens"][-1] == 1.0
    assert np.array_equal(item["form_vec"][-1], mist_view.mist_model.formula_to_dense("C6H12O6"))


def test_collate_pads_to_the_longest_spectrum():
    a = mist_view.featurize(mist_view.annotate(MZ, INTENSITY, PRECURSOR, "[M+H]+", "C6H12O6"))
    b = mist_view.featurize(mist_view.annotate(MZ[:2], INTENSITY[:2], PRECURSOR, "[M+H]+", "C6H12O6"))
    batch = mist_view.collate([a, b])
    longest = max(len(a["peak_type"]), len(b["peak_type"]))
    assert batch["form_vec"].shape == (2, longest, 18)
    assert batch["num_peaks"].tolist() == [len(a["peak_type"]), len(b["peak_type"])]
