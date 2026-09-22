import numpy as np
import pandas as pd
import pytest

from src import tiersim


def _make_train_df():
    return pd.DataFrame(
        {
            "inchikey14": ["K1", "K1", "K2", "K3"],
            "ingest_lib": ["gnps", "massbank", "gnps", "gnps"],
        }
    )


def test_label_tiers_assigns_tier1_sim_to_multi_library_structures():
    train_df = _make_train_df()

    tiers = tiersim.label_tiers(
        train_df, held_out_inchikeys={"K1"}, candidate_pool_inchikeys={"K1", "K2"}
    )

    assert tiers == {"K1": "tier1_sim"}


def test_label_tiers_assigns_tier2_sim_to_single_library_in_pool_structures():
    train_df = _make_train_df()

    tiers = tiersim.label_tiers(
        train_df, held_out_inchikeys={"K2"}, candidate_pool_inchikeys={"K1", "K2"}
    )

    assert tiers == {"K2": "tier2_sim"}


def test_label_tiers_assigns_tier3_sim_to_structures_outside_the_candidate_pool():
    train_df = _make_train_df()

    tiers = tiersim.label_tiers(
        train_df, held_out_inchikeys={"K3"}, candidate_pool_inchikeys={"K1", "K2"}
    )

    assert tiers == {"K3": "tier3_sim"}


def test_label_tiers_forced_tier3_fraction_reassigns_only_tier2_eligible_molecules():
    train_df = pd.DataFrame({"inchikey14": ["A", "B", "C", "D"], "ingest_lib": ["gnps"] * 4})
    held_out = {"A", "B", "C", "D"}
    pool = {"A", "B", "C", "D"}

    tiers = tiersim.label_tiers(train_df, held_out, pool, forced_tier3_fraction=0.5, random_state=42)

    assert set(tiers.keys()) == held_out
    assert list(tiers.values()).count("tier3_sim") == 2
    assert list(tiers.values()).count("tier2_sim") == 2


def test_label_tiers_forced_tier3_fraction_never_reassigns_tier1_sim_molecules():
    train_df = _make_train_df()

    tiers = tiersim.label_tiers(
        train_df,
        held_out_inchikeys={"K1"},
        candidate_pool_inchikeys={"K1", "K2"},
        forced_tier3_fraction=1.0,
        random_state=42,
    )

    assert tiers == {"K1": "tier1_sim"}


def test_label_tiers_is_deterministic_given_random_state():
    train_df = pd.DataFrame({"inchikey14": ["A", "B", "C", "D"], "ingest_lib": ["gnps"] * 4})
    held_out = {"A", "B", "C", "D"}
    pool = {"A", "B", "C", "D"}

    tiers_a = tiersim.label_tiers(train_df, held_out, pool, forced_tier3_fraction=0.5, random_state=7)
    tiers_b = tiersim.label_tiers(train_df, held_out, pool, forced_tier3_fraction=0.5, random_state=7)

    assert tiers_a == tiers_b


def _make_pool_train_df():
    return pd.DataFrame(
        {
            "inchikey14": ["K1", "K1", "K2", "K3"],
            "ingest_lib": ["gnps", "massbank", "gnps", "gnps"],
        }
    )


def test_build_library_pool_mask_keeps_the_base_fold_train_mask():
    train_df = _make_pool_train_df()
    fold_train_mask = pd.Series([False, False, True, True], index=train_df.index)
    tiers = {"K1": "tier1_sim"}

    mask = tiersim.build_library_pool_mask(train_df, fold_train_mask, tiers, random_state=42)

    assert mask[2] and mask[3]


def test_build_library_pool_mask_adds_exactly_one_library_for_tier1_sim_molecules():
    train_df = _make_pool_train_df()
    fold_train_mask = pd.Series([False, False, False, False], index=train_df.index)
    tiers = {"K1": "tier1_sim"}

    mask = tiersim.build_library_pool_mask(train_df, fold_train_mask, tiers, random_state=42)

    assert mask[[0, 1]].sum() == 1


def test_build_library_pool_mask_does_not_touch_non_tier1_sim_molecules():
    train_df = _make_pool_train_df()
    fold_train_mask = pd.Series([False, False, False, False], index=train_df.index)
    tiers = {"K2": "tier2_sim", "K3": "tier3_sim"}

    mask = tiersim.build_library_pool_mask(train_df, fold_train_mask, tiers, random_state=42)

    assert not mask.any()


def test_build_query_rows_excludes_rows_reserved_for_the_library_pool():
    train_df = _make_pool_train_df()
    fold_train_mask = pd.Series([False, False, False, False], index=train_df.index)
    tiers = {"K1": "tier1_sim"}
    library_mask = tiersim.build_library_pool_mask(train_df, fold_train_mask, tiers, random_state=42)

    query_rows = tiersim.build_query_rows(train_df, tiers, library_mask)

    assert len(query_rows) == 1
    assert train_df.loc[query_rows, "inchikey14"].iloc[0] == "K1"


def test_build_query_rows_returns_all_rows_for_single_library_held_out_molecules():
    train_df = _make_pool_train_df()
    fold_train_mask = pd.Series([False, False, False, False], index=train_df.index)
    tiers = {"K2": "tier2_sim"}
    library_mask = tiersim.build_library_pool_mask(train_df, fold_train_mask, tiers, random_state=42)

    query_rows = tiersim.build_query_rows(train_df, tiers, library_mask)

    assert list(query_rows) == [2]


def _make_capped_train_df():
    # K1 has 5 rows, K2 has 2, K3 has 1
    return pd.DataFrame(
        {
            "inchikey14": ["K1"] * 5 + ["K2"] * 2 + ["K3"],
            "ingest_lib": ["gnps"] * 8,
        }
    )


def test_cap_rows_per_molecule_limits_each_molecule_to_max_rows():
    train_df = _make_capped_train_df()

    capped = tiersim.cap_rows_per_molecule(train_df, train_df.index, max_rows=2, random_state=42)

    counts = train_df.loc[capped, "inchikey14"].value_counts()
    assert counts["K1"] == 2
    assert counts["K2"] == 2
    assert counts["K3"] == 1


def test_cap_rows_per_molecule_keeps_every_row_when_under_the_cap():
    train_df = _make_capped_train_df()

    capped = tiersim.cap_rows_per_molecule(train_df, train_df.index, max_rows=10, random_state=42)

    assert list(capped) == list(train_df.index)


def test_cap_rows_per_molecule_only_returns_rows_it_was_given():
    train_df = _make_capped_train_df()
    rows = pd.Index([0, 1, 2, 5])  # three K1 rows and one K2 row

    capped = tiersim.cap_rows_per_molecule(train_df, rows, max_rows=2, random_state=42)

    assert set(capped).issubset(set(rows))
    assert train_df.loc[capped, "inchikey14"].value_counts()["K1"] == 2


def test_cap_rows_per_molecule_returns_an_ascending_index():
    train_df = _make_capped_train_df()

    capped = tiersim.cap_rows_per_molecule(train_df, train_df.index, max_rows=3, random_state=42)

    assert list(capped) == sorted(capped)


def test_cap_rows_per_molecule_is_deterministic_given_random_state():
    train_df = _make_capped_train_df()

    first = tiersim.cap_rows_per_molecule(train_df, train_df.index, max_rows=2, random_state=7)
    second = tiersim.cap_rows_per_molecule(train_df, train_df.index, max_rows=2, random_state=7)

    assert list(first) == list(second)


def test_cap_rows_per_molecule_handles_an_empty_row_set():
    train_df = _make_capped_train_df()

    capped = tiersim.cap_rows_per_molecule(train_df, pd.Index([]), max_rows=2, random_state=42)

    assert len(capped) == 0
