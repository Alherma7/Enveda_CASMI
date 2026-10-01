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


def _two_spectra_query():
    proton = config.ADDUCTS["[M+H]+"][2]
    return pd.DataFrame(
        {
            "molecule_id": ["m1", "m1", "m1"],
            "precursor_mz": [100.0 + proton, 100.0 + config.ADDUCTS["[M+Na]+"][2], np.nan],
            "adduct": ["[M+H]+", "[M+Na]+", "[M+H]+"],
            "ms2_mzs": [np.array([50.0, 60.0]), np.array([90.0, 95.0]), np.array([50.0])],
            "ms2_normalized_intensities": [np.array([1.0, 0.5]), np.array([1.0, 0.5]), np.array([1.0])],
        }
    )


def test_reference_library_keeps_adducts_in_sorted_order():
    library_df = _make_query_and_library()[1]
    library_df.loc[1, "adduct"] = "[M+Na]+"
    library = candidates.build_reference_library(library_df)
    assert dict(zip(library.inchikey14, library.adduct)) == {"AAAA": "[M+H]+", "BBBB": "[M+Na]+"}


def test_detail_has_one_column_per_query_row_and_zeros_where_skipped():
    library = candidates.build_reference_library(_make_query_and_library()[1])
    detail = channel1.predict_channel1_detail(_two_spectra_query(), library)["m1"]
    assert detail.n_spectra == 3
    assert detail.per_spectrum["AAAA"].shape == (3,)
    assert detail.per_spectrum["AAAA"][0] > 0.9 and detail.per_spectrum["AAAA"][2] == 0.0  # row 2: NaN mass, skipped
    assert detail.per_spectrum["BBBB"][1] > 0.9


def test_detail_same_adduct_only_counts_matching_adducts():
    library = candidates.build_reference_library(_make_query_and_library()[1])  # both references [M+H]+
    detail = channel1.predict_channel1_detail(_two_spectra_query(), library)["m1"]
    # BBBB's real match is the [M+Na]+ query row (row 1); its same-adduct score only sees row 0's ~0 score
    assert detail.same_adduct["BBBB"] == pytest.approx(detail.per_spectrum["BBBB"][0])
    assert detail.same_adduct["BBBB"] < 0.01 < detail.per_spectrum["BBBB"][1]
    assert detail.same_adduct["AAAA"] == pytest.approx(detail.per_spectrum["AAAA"][0])


def test_predict_channel1_is_the_reduction_of_the_detail():
    library = candidates.build_reference_library(_make_query_and_library()[1])
    query = _two_spectra_query()
    assert channel1.predict_channel1(query, library) == channel1.detail_to_predictions(
        channel1.predict_channel1_detail(query, library))


def test_detail_omits_molecules_without_hits():
    library = candidates.build_reference_library(_make_query_and_library()[1])
    query = _two_spectra_query()
    query["precursor_mz"] = 500.0
    assert channel1.predict_channel1_detail(query, library) == {}
