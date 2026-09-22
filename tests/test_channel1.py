import numpy as np
import pandas as pd
import pytest

from src import candidates, channel1, config


def _make_query_and_library():
    proton = config.ADDUCTS["[M+H]+"][2]
    library_df = pd.DataFrame(
        {
            "inchikey14": ["AAAA", "BBBB"],
            "precursor_mz": [100.0 + proton, 100.0 + proton],
            "adduct": ["[M+H]+", "[M+H]+"],
            "ms2_mzs": [np.array([50.0, 60.0]), np.array([90.0, 95.0])],
            "ms2_normalized_intensities": [np.array([1.0, 0.5]), np.array([1.0, 0.5])],
        }
    )
    query_df = pd.DataFrame(
        {
            "molecule_id": ["m1"],
            "precursor_mz": [100.0 + proton],
            "adduct": ["[M+H]+"],
            "ms2_mzs": [np.array([50.0, 60.0])],
            "ms2_normalized_intensities": [np.array([1.0, 0.5])],
        }
    )
    return query_df, library_df


def test_predict_channel1_ranks_the_matching_candidate_first():
    query_df, library_df = _make_query_and_library()
    library = candidates.build_reference_library(library_df)

    predictions = channel1.predict_channel1(query_df, library, ppm_window=8.5)

    assert predictions["m1"][0][0] == "AAAA"
    assert predictions["m1"][0][1] > predictions["m1"][1][1]


def test_predict_channel1_excludes_candidates_outside_the_ppm_window():
    query_df, library_df = _make_query_and_library()
    library_df.loc[1, "precursor_mz"] = 1000.0
    library = candidates.build_reference_library(library_df)

    predictions = channel1.predict_channel1(query_df, library, ppm_window=8.5)

    assert [key for key, _ in predictions["m1"]] == ["AAAA"]


def test_predict_channel1_aggregates_multiple_query_spectra_by_max_score():
    library_df = _make_query_and_library()[1]
    library = candidates.build_reference_library(library_df)
    proton = config.ADDUCTS["[M+H]+"][2]
    query_df = pd.DataFrame(
        {
            "molecule_id": ["m1", "m1"],
            "precursor_mz": [100.0 + proton, 100.0 + proton],
            "adduct": ["[M+H]+", "[M+H]+"],
            "ms2_mzs": [np.array([50.0, 60.0]), np.array([999.0])],
            "ms2_normalized_intensities": [np.array([1.0, 0.5]), np.array([1.0])],
        }
    )

    predictions = channel1.predict_channel1(query_df, library, ppm_window=8.5)

    assert predictions["m1"][0][0] == "AAAA"


def test_predict_channel1_cosine_arm_also_ranks_the_matching_candidate_first():
    query_df, library_df = _make_query_and_library()
    library = candidates.build_reference_library(library_df, entropy_weight=False)

    predictions = channel1.predict_channel1(query_df, library, ppm_window=8.5, entropy_weight=False)

    assert predictions["m1"][0][0] == "AAAA"


def test_predict_channel1_cosine_arm_falls_back_when_library_has_no_precomputed_spectra():
    query_df, library_df = _make_query_and_library()
    library = candidates.build_reference_library(library_df, entropy_weight=False)
    library.cleaned_spectra = None  # simulate a library built without the precomputed cache

    predictions = channel1.predict_channel1(query_df, library, ppm_window=8.5, entropy_weight=False)

    assert predictions["m1"][0][0] == "AAAA"


def test_inchikey14_to_smiles_picks_one_representative_smiles_per_structure():
    train_df = pd.DataFrame({"inchikey14": ["AAAA", "AAAA", "BBBB"], "normalized_smiles": ["CCO", "CCO", "CCN"]})

    lookup = channel1.inchikey14_to_smiles(train_df)

    assert lookup == {"AAAA": "CCO", "BBBB": "CCN"}


def test_to_submission_format_maps_inchikey14_to_smiles_and_truncates_to_topn():
    ranked = {"m1": [("AAAA", 0.9), ("BBBB", 0.5), ("CCCC", 0.1)]}
    smiles_lookup = {"AAAA": "CCO", "BBBB": "CCN", "CCCC": "CCC"}

    submission = channel1.to_submission_format(ranked, smiles_lookup, topn=2)

    assert submission == {"m1": ["CCO", "CCN"]}


def test_to_submission_format_skips_candidates_missing_from_the_smiles_lookup():
    ranked = {"m1": [("AAAA", 0.9), ("UNKNOWN", 0.5)]}
    smiles_lookup = {"AAAA": "CCO"}

    submission = channel1.to_submission_format(ranked, smiles_lookup, topn=25)

    assert submission == {"m1": ["CCO"]}
