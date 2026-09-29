import numpy as np
import pandas as pd
import pytest
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem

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



def test_formula_and_morgan_match_rdkit():
    formula, packed = mist_view.formula_and_morgan("OCC1OC(O)C(O)C(O)C1O")
    assert formula == "C6H12O6" and packed.dtype == np.uint8 and packed.shape == (512,)
    fp = AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles("OCC1OC(O)C(O)C(O)C1O"), 2, nBits=4096)
    bits = np.zeros((0,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp, bits)
    assert np.array_equal(np.unpackbits(packed), bits.astype(np.uint8))


def test_formula_and_morgan_is_silent(capfd):
    # the old RDKit call printed a deprecation warning per molecule: 727k lines on the pool build
    capfd.readouterr()
    mist_view.formula_and_morgan("OCC1OC(O)C(O)C(O)C1O")
    assert "DEPRECATION" not in capfd.readouterr().err


def test_formula_and_morgan_unparseable_smiles():
    formula, packed = mist_view.formula_and_morgan("not a smiles")
    assert formula == "" and not packed.any()


def test_candidate_scores_cosine_per_own_formula_and_nan_otherwise():
    pred = np.zeros(4096)
    pred[:8] = 1.0
    bits = np.zeros((3, 4096), dtype=np.uint8)
    bits[0, :8] = 1       # same bits as the prediction -> cosine 1
    bits[1, 8:16] = 1     # disjoint -> cosine 0
    bits[2, :8] = 1       # formula without prediction -> NaN
    packed = np.packbits(bits, axis=1)
    out = mist_view.candidate_scores({"C6H12O6": pred}, np.array(["C6H12O6", "C6H12O6", "C5H10O5"]), packed)
    assert np.isclose(out[0], 1.0) and np.isclose(out[1], 0.0) and np.isnan(out[2])


def test_scorer_returns_none_without_usable_spectra():
    rows = pd.DataFrame({"ms2_mzs": [MZ], "ms2_normalized_intensities": [INTENSITY],
                         "precursor_mz": [PRECURSOR], "adduct": ["[M-H]-"]})
    scorer = mist_view.MistScorer(model=None, formulas=np.array(["C6H12O6"]), morgan=np.zeros((1, 512), np.uint8))
    assert scorer.scores(rows, np.array([0])) is None


@pytest.mark.skipif(not mist_view.Path("models/mist/mist_msg.pt").exists(), reason="checkpoint not extracted")
def test_molecule_predictions_one_entry_per_usable_formula():
    model = mist_view.load_encoder("models/mist/mist_msg.pt")
    rows = pd.DataFrame({"ms2_mzs": [MZ, MZ], "ms2_normalized_intensities": [INTENSITY, INTENSITY],
                         "precursor_mz": [PRECURSOR, PRECURSOR], "adduct": ["[M+H]+", "[M-H]-"]})
    preds = mist_view.molecule_predictions(model, rows, {"C6H12O6", "C6H12O6Hg"})
    assert set(preds) == {"C6H12O6"} and preds["C6H12O6"].shape == (4096,)


def test_max_peaks_matches_massspecgym_preprocessing():
    # MassSpecGym's default_subformulae JSONs (mist_msg.pt's training input) cap at 60 peaks, not MIST's 50
    assert mist_view.MAX_PEAKS == 60


@pytest.mark.skipif(not (mist_view.Path("models/mist/mist_check.npz").exists()
                         and mist_view.Path("models/mist/mist_msg.pt").exists()), reason="checkpoint not local")
def test_self_check_reproduces_the_stored_predictions():
    model = mist_view.load_encoder("models/mist/mist_msg.pt")
    assert mist_view.self_check_max_diff(model, "models/mist/mist_check.npz") < 1e-5
