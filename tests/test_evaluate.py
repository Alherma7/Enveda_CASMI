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


import numpy as np


def test_paired_repeat_gate_passes_on_a_clear_consistent_win():
    deltas = np.array([0.05, 0.06, 0.055, 0.052, 0.048])
    result = evaluate.paired_repeat_gate(deltas)
    assert result.passed is True
    assert result.mean > 0
    assert result.ci_low > 0


def test_paired_repeat_gate_fails_when_ci_crosses_min_effect_size():
    deltas = np.array([0.01, -0.02, 0.03, -0.01, 0.02])
    result = evaluate.paired_repeat_gate(deltas)
    assert result.passed is False
    assert result.ci_low <= 0.0 <= result.ci_high


def test_paired_repeat_gate_requires_min_effect_size_not_just_a_positive_ci():
    # CI is fully positive but tiny (below a stated minimum effect size) —
    # must not pass once a minimum effect size is required.
    deltas = np.array([0.0011, 0.0009, 0.0010, 0.0012, 0.0008])
    result = evaluate.paired_repeat_gate(deltas, min_effect_size=0.003)
    assert result.ci_low > 0  # CI itself is positive
    assert result.passed is False  # but doesn't clear the minimum effect size


def test_paired_repeat_gate_raises_on_fewer_than_two_repeats():
    import pytest
    with pytest.raises(ValueError):
        evaluate.paired_repeat_gate(np.array([0.05]))


def test_paired_repeat_gate_uses_standard_error_not_single_repeat_spread():
    # Regression test for the exact DaT-Parkinson rung-4 bug: the CI width
    # must shrink as more (consistent) repeats are added, because it's
    # built from sd/sqrt(n), not from a fixed single-repeat sd.
    # Fixture: same spread (std dev), only n varies. This isolates the
    # effect of sqrt(n) in the denominator; a buggy sd-only formula (no sqrt(n))
    # would show no narrowing and would silently pass a naive test.
    few_repeats = np.array([0.04, 0.06])
    many_repeats = np.array([0.04, 0.06, 0.04, 0.06, 0.04, 0.06, 0.04, 0.06])

    few_result = evaluate.paired_repeat_gate(few_repeats)
    many_result = evaluate.paired_repeat_gate(many_repeats)

    few_width = few_result.ci_high - few_result.ci_low
    many_width = many_result.ci_high - many_result.ci_low
    assert many_width < few_width


def test_paired_bootstrap_ci_is_ordered_and_deterministic_given_seed():
    deltas = np.array([0.01, 0.02, -0.01, 0.03, 0.015, 0.005, -0.005, 0.02])

    low_a, high_a = evaluate.paired_bootstrap_ci(deltas, n_bootstrap=2000, random_state=0)
    low_b, high_b = evaluate.paired_bootstrap_ci(deltas, n_bootstrap=2000, random_state=0)

    assert low_a <= high_a
    assert (low_a, high_a) == (low_b, high_b)
