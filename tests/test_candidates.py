import numpy as np
import pandas as pd
import pytest

from src import candidates, config


def _make_library_df():
    proton = config.ADDUCTS["[M+H]+"][2]
    return pd.DataFrame(
        {
            "inchikey14": ["AAAA", "BBBB"],
            "precursor_mz": [100.0 + proton, 200.0 + proton],
            "adduct": ["[M+H]+", "[M+H]+"],
            "ms2_mzs": [np.array([50.0, 60.0]), np.array([70.0, 80.0])],
            "ms2_normalized_intensities": [np.array([1.0, 0.5]), np.array([1.0, 0.8])],
        }
    )


def test_build_reference_library_sorts_by_ascending_neutral_mass():
    library_df = _make_library_df().iloc[::-1].reset_index(drop=True)

    library = candidates.build_reference_library(library_df)

    assert list(library.neutral_mass) == sorted(library.neutral_mass)
    assert library.neutral_mass[0] == pytest.approx(100.0, abs=1e-6)
    assert library.inchikey14[0] == "AAAA"


def test_build_reference_library_drops_rows_with_unsupported_adducts():
    library_df = _make_library_df()
    library_df.loc[2] = {
        "inchikey14": "CCCC",
        "precursor_mz": 999.0,
        "adduct": "[2M+Na]+",
        "ms2_mzs": np.array([10.0]),
        "ms2_normalized_intensities": np.array([1.0]),
    }

    library = candidates.build_reference_library(library_df)

    assert "CCCC" not in library.inchikey14
    assert len(library.inchikey14) == 2


def test_build_reference_library_stores_cleaned_spectra_per_row():
    library_df = _make_library_df()

    library = candidates.build_reference_library(library_df, entropy_weight=False)

    assert len(library.cleaned_mz) == 2
    for probs in library.cleaned_probs:
        assert probs.sum() == pytest.approx(1.0)


def test_build_reference_library_precomputes_matchms_spectra_only_for_cosine_arm():
    library_df = _make_library_df()

    cosine_library = candidates.build_reference_library(library_df, entropy_weight=False)
    entropy_library = candidates.build_reference_library(library_df, entropy_weight=True)

    assert cosine_library.cleaned_spectra is not None
    assert len(cosine_library.cleaned_spectra) == 2
    assert all(spectrum is not None for spectrum in cosine_library.cleaned_spectra)
    assert entropy_library.cleaned_spectra is None


def test_build_reference_library_strips_peaks_above_precursor_plus_2da():
    library_df = _make_library_df()
    # AAAA's precursor is ~101.0073; add a peak at 200.0, far above precursor+2
    library_df.at[0, "ms2_mzs"] = np.array([50.0, 60.0, 200.0])
    library_df.at[0, "ms2_normalized_intensities"] = np.array([1.0, 0.5, 5.0])

    library = candidates.build_reference_library(library_df, entropy_weight=False)

    assert 200.0 not in library.cleaned_mz[0]


def test_candidates_within_ppm_finds_the_matching_mass():
    library_df = _make_library_df()
    library = candidates.build_reference_library(library_df)

    idx = candidates.candidates_within_ppm(library, target_mass=100.0, ppm_window=8.5)

    assert list(idx) == [0]
    assert library.inchikey14[idx[0]] == "AAAA"


def test_candidates_within_ppm_excludes_masses_outside_the_window():
    library_df = _make_library_df()
    library = candidates.build_reference_library(library_df)

    idx = candidates.candidates_within_ppm(library, target_mass=100.0, ppm_window=1.0)

    assert list(idx) == [0]
    idx_far = candidates.candidates_within_ppm(library, target_mass=150.0, ppm_window=8.5)
    assert len(idx_far) == 0


def test_reachable_row_mask_keeps_only_rows_inside_some_query_window():
    library_mass = np.array([100.0, 200.0, 300.0, 400.0])

    mask = candidates.reachable_row_mask(library_mass, np.array([200.0, 400.0]), ppm_window=8.5)

    assert list(mask) == [False, True, False, True]


def test_reachable_row_mask_covers_every_row_a_window_spans():
    library_mass = np.array([100.0, 100.0000005, 100.000001, 500.0])

    mask = candidates.reachable_row_mask(library_mass, np.array([100.0]), ppm_window=8.5)

    assert list(mask) == [True, True, True, False]


def test_reachable_row_mask_agrees_with_candidates_within_ppm():
    """The mask must be exactly the union of `candidates_within_ppm`'s hits --
    that equivalence is what makes prefiltering result-preserving."""
    rng = np.random.default_rng(0)
    library_mass = np.sort(rng.uniform(100.0, 900.0, size=500))
    query_mass = rng.uniform(100.0, 900.0, size=20)
    library = candidates.ReferenceLibrary(
        inchikey14=np.arange(500), neutral_mass=library_mass, cleaned_mz=[], cleaned_probs=[]
    )

    mask = candidates.reachable_row_mask(library_mass, query_mass, ppm_window=500.0)

    expected = np.zeros(500, dtype=bool)
    for mass in query_mass:
        expected[candidates.candidates_within_ppm(library, mass, ppm_window=500.0)] = True
    assert mask.sum() > 0
    np.testing.assert_array_equal(mask, expected)


def test_reachable_row_mask_ignores_nan_query_masses():
    library_mass = np.array([100.0, 200.0])

    mask = candidates.reachable_row_mask(library_mass, np.array([np.nan, 200.0]), ppm_window=8.5)

    assert list(mask) == [False, True]


def test_reachable_row_mask_returns_all_false_when_there_are_no_valid_queries():
    library_mass = np.array([100.0, 200.0])

    mask = candidates.reachable_row_mask(library_mass, np.array([np.nan]), ppm_window=8.5)

    assert not mask.any()
    assert len(mask) == 2
