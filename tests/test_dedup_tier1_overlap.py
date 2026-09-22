import numpy as np
import pandas as pd

from src import dedup

_PEAKS7 = np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0])
_INTENS7 = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4])


def _make_train_df():
    return pd.DataFrame(
        {
            "inchikey14": ["DUP1", "DUP1", "REAL1", "REAL1"],
            "ingest_lib": ["libA", "libB", "libA", "libB"],
            "collision_energy_ev": [
                np.array([20.0]), np.array([20.0]),  # DUP1: comparable energy, identical peaks
                np.array([20.0]), np.array([25.0]),  # REAL1: comparable energy, shifted peaks
            ],
            "ms2_mzs": [_PEAKS7, _PEAKS7, _PEAKS7, _PEAKS7 + 50.0],
            "ms2_normalized_intensities": [_INTENS7, _INTENS7, _INTENS7, _INTENS7[::-1]],
        }
    )


def test_find_tier1_reference_overlap_flags_the_true_duplicate():
    train_df = _make_train_df()
    tiers = {"DUP1": "tier1_sim", "REAL1": "tier1_sim"}
    library_mask = pd.Series([True, False, True, False], index=train_df.index)
    query_rows = pd.Index([1, 3])

    result = dedup.find_tier1_reference_overlap(train_df, tiers, library_mask, query_rows)

    assert result.loc["DUP1", "rule_duplicate"]
    assert result.loc["DUP1", "max_cosine"] == 1.0


def test_find_tier1_reference_overlap_does_not_flag_a_genuinely_different_pair():
    train_df = _make_train_df()
    tiers = {"DUP1": "tier1_sim", "REAL1": "tier1_sim"}
    library_mask = pd.Series([True, False, True, False], index=train_df.index)
    query_rows = pd.Index([1, 3])

    result = dedup.find_tier1_reference_overlap(train_df, tiers, library_mask, query_rows)

    assert not result.loc["REAL1", "rule_duplicate"]


def test_find_tier1_reference_overlap_ignores_non_tier1_sim_molecules():
    train_df = _make_train_df()
    tiers = {"DUP1": "tier1_sim", "REAL1": "tier2_sim"}
    library_mask = pd.Series([True, False, True, False], index=train_df.index)
    query_rows = pd.Index([1, 3])

    result = dedup.find_tier1_reference_overlap(train_df, tiers, library_mask, query_rows)

    assert list(result.index) == ["DUP1"]


def test_find_tier1_reference_overlap_nan_cosine_when_no_comparable_energy_pair():
    train_df = _make_train_df()
    train_df.loc[1, "collision_energy_ev"] = np.array([200.0])  # now 20.0 vs 200.0 -> not comparable
    tiers = {"DUP1": "tier1_sim"}
    library_mask = pd.Series([True, False, False, False], index=train_df.index)
    query_rows = pd.Index([1])

    result = dedup.find_tier1_reference_overlap(train_df, tiers, library_mask, query_rows)

    assert not result.loc["DUP1", "rule_duplicate"]
    assert np.isnan(result.loc["DUP1", "max_cosine"])


def _make_hub_train_df(n=200):
    return pd.DataFrame(
        {
            "inchikey14": ["HUB"] * n + ["HUB"] * n,
            "ingest_lib": ["libA"] * n + ["libB"] * n,
            "collision_energy_ev": [np.array([20.0])] * (2 * n),
            "ms2_mzs": [_PEAKS7] * (2 * n),
            "ms2_normalized_intensities": [_INTENS7] * (2 * n),
        }
    )


def test_find_tier1_reference_overlap_caps_hub_molecule_rows_but_still_detects_duplicates():
    n = 200
    train_df = _make_hub_train_df(n)
    tiers = {"HUB": "tier1_sim"}
    library_mask = pd.Series([True] * n + [False] * n, index=train_df.index)
    query_rows = pd.Index(range(n, 2 * n))

    # every row is identical, so even a small random subsample (max_rows_per_side=10,
    # 10x10=100 pairs instead of 200x200=40,000) must still find the duplicate
    result = dedup.find_tier1_reference_overlap(
        train_df, tiers, library_mask, query_rows, max_rows_per_side=10, random_state=42
    )

    assert result.loc["HUB", "rule_duplicate"]
    assert result.loc["HUB", "max_cosine"] == 1.0


def test_find_tier1_reference_overlap_capping_is_deterministic():
    n = 200
    train_df = _make_hub_train_df(n)
    tiers = {"HUB": "tier1_sim"}
    library_mask = pd.Series([True] * n + [False] * n, index=train_df.index)
    query_rows = pd.Index(range(n, 2 * n))

    result_a = dedup.find_tier1_reference_overlap(
        train_df, tiers, library_mask, query_rows, max_rows_per_side=10, random_state=7
    )
    result_b = dedup.find_tier1_reference_overlap(
        train_df, tiers, library_mask, query_rows, max_rows_per_side=10, random_state=7
    )

    pd.testing.assert_frame_equal(result_a, result_b)
