import rdkit

from src import evaluate, config

GLUCOSE_STEREO = "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"
GLUCOSE_FLAT = "OCC1OC(O)C(O)C(O)C1O"
GLUCOSE_INCHIKEY14 = "WQZGKKKJIJFFOK"


def test_rdkit_version_matches_pinned_requirement():
    """Verify installed RDKit version matches the grader's pinned version."""
    assert rdkit.__version__ == config.RDKIT_VERSION_REQUIRED


def test_canonicalize_matches_documented_glucose_stereo_form():
    assert evaluate.canonicalize_to_inchikey14(GLUCOSE_STEREO) == GLUCOSE_INCHIKEY14


def test_canonicalize_matches_documented_glucose_flat_form():
    assert evaluate.canonicalize_to_inchikey14(GLUCOSE_FLAT) == GLUCOSE_INCHIKEY14


def test_canonicalize_invalid_smiles_returns_none():
    assert evaluate.canonicalize_to_inchikey14("not a smiles") is None


def test_reciprocal_rank_scores_first_position_as_one():
    assert evaluate.reciprocal_rank([GLUCOSE_FLAT, "CCO"], GLUCOSE_STEREO) == 1.0


def test_reciprocal_rank_scores_second_position_as_half():
    assert evaluate.reciprocal_rank(["CCO", GLUCOSE_FLAT], GLUCOSE_STEREO) == 0.5


def test_reciprocal_rank_returns_zero_when_no_match():
    assert evaluate.reciprocal_rank(["CCO", "CCN"], GLUCOSE_STEREO) == 0.0


def test_reciprocal_rank_ignores_candidates_past_k():
    predicted = ["CCO"] * 25 + [GLUCOSE_FLAT]
    assert evaluate.reciprocal_rank(predicted, GLUCOSE_STEREO, k=25) == 0.0


def test_reciprocal_rank_raises_on_unparseable_answer():
    import pytest
    with pytest.raises(ValueError):
        evaluate.reciprocal_rank(["CCO"], "not a smiles")


def test_mrr_at_25_averages_across_molecules():
    predictions = {"m1": [GLUCOSE_FLAT], "m2": ["CCO"]}
    answers = {"m1": GLUCOSE_STEREO, "m2": GLUCOSE_STEREO}
    assert evaluate.mrr_at_25(predictions, answers) == 0.5


def test_mrr_at_25_scores_zero_for_missing_prediction():
    predictions = {"m1": [GLUCOSE_FLAT]}
    answers = {"m1": GLUCOSE_STEREO, "m2": GLUCOSE_STEREO}
    assert evaluate.mrr_at_25(predictions, answers) == 0.5  # m2 defaults to []
