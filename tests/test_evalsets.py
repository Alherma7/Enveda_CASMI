import numpy as np
import pandas as pd
import pytest

from src import evalsets


def _make_train_df():
    return pd.DataFrame(
        {
            "inchikey14": ["AAAA", "AAAA", "BBBB", "CCCC"],
            "ingest_lib": ["enveda-np-examples", "gnps", "enveda-np-examples", "riken"],
            "collision_energy_ev": [np.array([35.0]), np.array([40.0]), np.array([20.0]), np.array([80.0, 20.0])],
        }
    )


def test_build_np_examples_query_set_selects_only_that_library():
    train_df = _make_train_df()

    query_df, library_mask = evalsets.build_np_examples_query_set(train_df)

    assert set(query_df["inchikey14"]) == {"AAAA", "BBBB"}
    assert list(query_df["molecule_id"]) == list(query_df["inchikey14"])


def test_build_np_examples_query_set_library_mask_excludes_only_that_library():
    train_df = _make_train_df()

    _, library_mask = evalsets.build_np_examples_query_set(train_df)

    assert list(library_mask) == [False, True, False, True]


def test_build_np_examples_query_set_flags_single_35_80ev_rows():
    train_df = _make_train_df()

    query_df, _ = evalsets.build_np_examples_query_set(train_df)

    flags = dict(zip(query_df["inchikey14"], query_df["is_single_energy_3580"]))
    assert flags["AAAA"] is True  # single 35.0
    assert flags["BBBB"] is False  # single 20.0, not in {35, 80}


def test_is_single_energy_false_for_multi_value_collision_energy():
    assert evalsets._is_single_energy(np.array([35.0, 80.0])) is False


def test_is_single_energy_false_for_none():
    assert evalsets._is_single_energy(None) is False
