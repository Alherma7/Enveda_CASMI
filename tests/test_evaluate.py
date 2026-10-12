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
    # must shrink as more repeats are added, because it's built from
    # sd/sqrt(n), not from a fixed single-repeat sd.
    # Fixture: seeded random samples from the SAME distribution but different
    # sizes (n=5 vs n=50). This avoids the ddof=1-repetition confound from
    # deterministic patterns and isolates the sqrt(n) effect. A correct SE-based
    # implementation narrows the CI by ~sqrt(5/50) ≈ 0.316, while a buggy
    # sd-only formula (no /sqrt(n)) would only narrow by ~t_crit ratio (~0.9).
    rng = np.random.default_rng(123)
    few_repeats = rng.normal(loc=0.05, scale=0.02, size=5)
    many_repeats = rng.normal(loc=0.05, scale=0.02, size=50)

    few_result = evaluate.paired_repeat_gate(few_repeats)
    many_result = evaluate.paired_repeat_gate(many_repeats)

    few_width = few_result.ci_high - few_result.ci_low
    many_width = many_result.ci_high - many_result.ci_low
    # With n=5 vs n=50 and equal underlying spread, correct implementation
    # should narrow by factor ~0.316 (sqrt(5/50)); assert strong narrowing.
    assert many_width < few_width * 0.5


def test_paired_bootstrap_ci_is_ordered_and_deterministic_given_seed():
    deltas = np.array([0.01, 0.02, -0.01, 0.03, 0.015, 0.005, -0.005, 0.02])

    low_a, high_a = evaluate.paired_bootstrap_ci(deltas, n_bootstrap=2000, random_state=0)
    low_b, high_b = evaluate.paired_bootstrap_ci(deltas, n_bootstrap=2000, random_state=0)

    assert low_a <= high_a
    assert (low_a, high_a) == (low_b, high_b)


def test_canonicalize_to_inchikey14_is_memoized():
    """A full gate calls this tens of thousands of times on the same strings
    (~35 ms each uncached); the cache is what keeps scoring in minutes."""
    evaluate.canonicalize_to_inchikey14.cache_clear()

    first = evaluate.canonicalize_to_inchikey14(GLUCOSE_FLAT)
    hits_before = evaluate.canonicalize_to_inchikey14.cache_info().hits
    second = evaluate.canonicalize_to_inchikey14(GLUCOSE_FLAT)

    assert first == second == GLUCOSE_INCHIKEY14
    assert evaluate.canonicalize_to_inchikey14.cache_info().hits == hits_before + 1


def test_canonicalize_to_inchikey14_still_returns_none_for_unparseable_smiles():
    assert evaluate.canonicalize_to_inchikey14("not-a-smiles") is None


# Metric v14 (2026-10-09): stereochemistry is stripped BEFORE the tautomer canonicalization. This pair is the
# regression case of the official metric's own doctest: one stereocentre pins the enone double bond, so without
# the strip the two forms land on different tautomers (UMCVTKGFWFSNGJ vs PUSIBJUZNMNGHT).
ENONE_FLAT = "C=C(C)C1CCC2CCC(=O)C=C2C1"
ENONE_STEREO = "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1"


def test_canonicalize_strips_stereo_before_the_tautomer_step():
    evaluate.canonicalize_to_inchikey14.cache_clear()
    assert evaluate.canonicalize_to_inchikey14(ENONE_STEREO) == evaluate.canonicalize_to_inchikey14(ENONE_FLAT)
    assert evaluate.canonicalize_to_inchikey14(ENONE_STEREO) == "UMCVTKGFWFSNGJ"  # the key the official doctest names


def test_canonicalize_non_string_is_a_non_match():
    assert evaluate.canonicalize_to_inchikey14(float("nan")) is None


def test_reciprocal_rank_matches_a_stereo_form_that_pins_a_tautomer():
    evaluate.canonicalize_to_inchikey14.cache_clear()
    assert evaluate.reciprocal_rank([ENONE_STEREO], ENONE_FLAT) == 1.0
