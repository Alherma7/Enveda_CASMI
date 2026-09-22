import numpy as np
import pytest

from src import similarity


def test_clean_spectrum_drops_peaks_below_intensity_floor():
    mz = np.array([100.0, 200.0, 300.0])
    intensities = np.array([1000.0, 5.0, 500.0])  # 200 is 0.5% of max, below 1% floor

    out_mz, out_probs = similarity.clean_spectrum(
        mz, intensities, intensity_floor=0.01, entropy_weight=False
    )

    assert list(out_mz) == [100.0, 300.0]


def test_clean_spectrum_keeps_only_the_max_peaks_most_intense():
    mz = np.array([100.0, 200.0, 300.0, 400.0])
    intensities = np.array([10.0, 40.0, 30.0, 20.0])

    out_mz, _ = similarity.clean_spectrum(
        mz, intensities, intensity_floor=0.0, max_peaks=2, entropy_weight=False
    )

    assert list(out_mz) == [200.0, 300.0]  # the two most intense, sorted by mz


def test_clean_spectrum_returns_mz_sorted_ascending():
    mz = np.array([300.0, 100.0, 200.0])
    intensities = np.array([1.0, 1.0, 1.0])

    out_mz, _ = similarity.clean_spectrum(mz, intensities, intensity_floor=0.0, entropy_weight=False)

    assert list(out_mz) == [100.0, 200.0, 300.0]


def test_clean_spectrum_probabilities_sum_to_one():
    mz = np.array([100.0, 200.0, 300.0])
    intensities = np.array([5.0, 20.0, 3.0])

    _, probs = similarity.clean_spectrum(mz, intensities, intensity_floor=0.0, entropy_weight=False)

    assert probs.sum() == pytest.approx(1.0)


def test_clean_spectrum_returns_empty_arrays_for_empty_input():
    out_mz, out_probs = similarity.clean_spectrum(np.array([]), np.array([]))
    assert len(out_mz) == 0
    assert len(out_probs) == 0


def test_clean_spectrum_entropy_weighting_flattens_a_dominated_spectrum():
    mz = np.array([100.0, 200.0, 300.0])
    intensities = np.array([100.0, 1.0, 1.0])

    _, unweighted = similarity.clean_spectrum(mz, intensities, intensity_floor=0.0, entropy_weight=False)
    _, weighted = similarity.clean_spectrum(mz, intensities, intensity_floor=0.0, entropy_weight=True)

    assert unweighted[0] == pytest.approx(0.9804, abs=1e-3)
    assert weighted[0] == pytest.approx(0.6423, abs=1e-3)
    assert weighted[0] < unweighted[0]
    assert weighted.sum() == pytest.approx(1.0)


def test_clean_spectrum_entropy_weighting_leaves_high_entropy_spectra_unchanged():
    mz = np.arange(100.0, 100.0 + 25.0)  # 25 flat peaks -> entropy ~= ln(25) ~= 3.22
    intensities = np.ones(25)

    _, unweighted = similarity.clean_spectrum(mz, intensities, intensity_floor=0.0, entropy_weight=False)
    _, weighted = similarity.clean_spectrum(mz, intensities, intensity_floor=0.0, entropy_weight=True)

    np.testing.assert_allclose(weighted, unweighted)


def test_clean_spectrum_drops_peaks_above_precursor_plus_2da():
    mz = np.array([100.0, 200.0, 203.5, 300.0])  # precursor=200 -> keep <= 202
    intensities = np.array([10.0, 10.0, 10.0, 10.0])

    out_mz, _ = similarity.clean_spectrum(
        mz, intensities, precursor_mz=200.0, intensity_floor=0.0, entropy_weight=False
    )

    assert list(out_mz) == [100.0, 200.0]


def test_clean_spectrum_precursor_filter_is_a_noop_when_none():
    mz = np.array([100.0, 200.0, 300.0])
    intensities = np.array([10.0, 10.0, 10.0])

    without_precursor = similarity.clean_spectrum(
        mz, intensities, intensity_floor=0.0, entropy_weight=False
    )
    with_none_precursor = similarity.clean_spectrum(
        mz, intensities, precursor_mz=None, intensity_floor=0.0, entropy_weight=False
    )

    np.testing.assert_array_equal(without_precursor[0], with_none_precursor[0])
    np.testing.assert_array_equal(without_precursor[1], with_none_precursor[1])


def test_entropy_similarity_is_one_for_identical_spectra():
    mz = np.array([100.0, 200.0])
    probs = np.array([0.5, 0.5])

    score = similarity.entropy_similarity(mz, probs, mz, probs)

    assert score == pytest.approx(1.0, abs=1e-9)


def test_entropy_similarity_is_zero_for_completely_disjoint_spectra():
    query_mz, query_probs = np.array([100.0]), np.array([1.0])
    ref_mz, ref_probs = np.array([500.0]), np.array([1.0])

    score = similarity.entropy_similarity(query_mz, query_probs, ref_mz, ref_probs)

    assert score == pytest.approx(0.0, abs=1e-9)


def test_entropy_similarity_respects_mz_tolerance():
    query_mz, query_probs = np.array([100.0]), np.array([1.0])
    ref_mz, ref_probs = np.array([100.005]), np.array([1.0])

    close_tol = similarity.entropy_similarity(query_mz, query_probs, ref_mz, ref_probs, tolerance=0.01)
    tight_tol = similarity.entropy_similarity(query_mz, query_probs, ref_mz, ref_probs, tolerance=0.001)

    assert close_tol == pytest.approx(1.0, abs=1e-9)
    assert tight_tol == pytest.approx(0.0, abs=1e-9)


def test_entropy_similarity_returns_zero_for_empty_input():
    assert similarity.entropy_similarity(np.array([]), np.array([]), np.array([100.0]), np.array([1.0])) == 0.0
    assert similarity.entropy_similarity(np.array([100.0]), np.array([1.0]), np.array([]), np.array([])) == 0.0


def test_entropy_similarity_is_symmetric():
    a_mz, a_probs = np.array([100.0, 150.0]), np.array([0.7, 0.3])
    b_mz, b_probs = np.array([100.0, 200.0]), np.array([0.4, 0.6])

    forward = similarity.entropy_similarity(a_mz, a_probs, b_mz, b_probs)
    backward = similarity.entropy_similarity(b_mz, b_probs, a_mz, a_probs)

    assert forward == pytest.approx(backward)


def test_cosine_similarity_is_one_for_identical_spectra():
    mz = np.array([100.0, 150.0, 200.0])
    probs = np.array([0.2, 0.5, 0.3])

    score = similarity.cosine_similarity(mz, probs, mz, probs)

    assert score == pytest.approx(1.0, abs=1e-6)


def test_cosine_similarity_is_near_zero_for_disjoint_spectra():
    query_mz, query_probs = np.array([100.0, 150.0]), np.array([0.5, 0.5])
    ref_mz, ref_probs = np.array([500.0, 550.0]), np.array([0.5, 0.5])

    score = similarity.cosine_similarity(query_mz, query_probs, ref_mz, ref_probs)

    assert score == pytest.approx(0.0, abs=1e-6)


def test_cosine_similarity_returns_zero_for_empty_input():
    assert similarity.cosine_similarity(np.array([]), np.array([]), np.array([100.0]), np.array([1.0])) == 0.0
    assert similarity.cosine_similarity(np.array([100.0]), np.array([1.0]), np.array([]), np.array([])) == 0.0


def test_build_spectrum_returns_none_for_empty_input():
    assert similarity.build_spectrum(np.array([]), np.array([])) is None


def test_build_spectrum_returns_a_spectrum_for_nonempty_input():
    spectrum = similarity.build_spectrum(np.array([100.0, 200.0]), np.array([0.5, 0.5]))
    assert spectrum is not None


def test_cosine_similarity_from_spectra_matches_cosine_similarity():
    mz = np.array([100.0, 150.0, 200.0])
    probs = np.array([0.2, 0.5, 0.3])
    other_mz, other_probs = np.array([100.0, 160.0]), np.array([0.6, 0.4])

    direct = similarity.cosine_similarity(mz, probs, other_mz, other_probs)
    via_spectra = similarity.cosine_similarity_from_spectra(
        similarity.build_spectrum(mz, probs), similarity.build_spectrum(other_mz, other_probs)
    )

    assert via_spectra == pytest.approx(direct)


def test_cosine_similarity_from_spectra_returns_zero_when_either_spectrum_is_none():
    spectrum = similarity.build_spectrum(np.array([100.0]), np.array([1.0]))
    assert similarity.cosine_similarity_from_spectra(None, spectrum) == 0.0
    assert similarity.cosine_similarity_from_spectra(spectrum, None) == 0.0
    assert similarity.cosine_similarity_from_spectra(None, None) == 0.0


def test_cosine_greedy_instances_are_reused_per_tolerance():
    """The hot-path optimization: one CosineGreedy per tolerance, not one per
    pairwise call (measured 28 us vs 1,084 us per pair on real spectra)."""
    first = similarity._cosine_greedy(0.01)
    second = similarity._cosine_greedy(0.01)
    other = similarity._cosine_greedy(0.005)

    assert first is second
    assert other is not first
    assert other.tolerance == 0.005


def test_cosine_similarity_is_unchanged_by_the_reused_instance():
    """Reusing the instance and skipping metadata harmonization must not move
    any score — this is the guard that the speedup stayed result-preserving."""
    from matchms import Spectrum
    from matchms.similarity import CosineGreedy

    mz, probs = np.array([100.0, 150.0, 200.0]), np.array([0.2, 0.5, 0.3])
    other_mz, other_probs = np.array([100.005, 150.0, 300.0]), np.array([0.4, 0.4, 0.2])

    fresh = float(
        CosineGreedy(tolerance=0.01)
        .pair(
            Spectrum(mz=other_mz, intensities=other_probs, metadata={}),
            Spectrum(mz=mz, intensities=probs, metadata={}),
        )["score"]
    )

    assert similarity.cosine_similarity(mz, probs, other_mz, other_probs) == pytest.approx(fresh)


def test_build_spectrum_keeps_the_cleaned_peaks_verbatim():
    mz, probs = np.array([100.0, 150.0]), np.array([0.25, 0.75])

    spectrum = similarity.build_spectrum(mz, probs)

    np.testing.assert_allclose(spectrum.peaks.mz, mz)
    np.testing.assert_allclose(spectrum.peaks.intensities, probs)
