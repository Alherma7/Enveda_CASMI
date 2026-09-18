import numpy as np
import pandas as pd
import pytest

from src import data


def test_load_raw_data_reads_parquet(tmp_path):
    path = tmp_path / "fixture.parquet"
    expected = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    expected.to_parquet(path)

    result = data.load_raw_data(path)

    pd.testing.assert_frame_equal(result.reset_index(drop=True), expected)


def _make_grouped_fixture():
    # 5 unique inchikey14 groups, with 2-5 rows each (mimics multiple spectra
    # per structure) — the exact scenario a row-level split would leak.
    rows = []
    for group_id, n_rows in zip(["G1", "G2", "G3", "G4", "G5"], [5, 4, 3, 2, 6]):
        for _ in range(n_rows):
            rows.append({"inchikey14": group_id, "value": np.random.rand()})
    return pd.DataFrame(rows)


def test_split_by_inchikey14_never_splits_a_group_across_folds():
    df = _make_grouped_fixture()

    folds = data.split_by_inchikey14(df, n_splits=5)

    assert len(folds) == 5
    for train_idx, val_idx in folds:
        train_groups = set(df.iloc[train_idx]["inchikey14"])
        val_groups = set(df.iloc[val_idx]["inchikey14"])
        assert train_groups.isdisjoint(val_groups)


def test_split_by_inchikey14_covers_every_row_exactly_once_as_validation():
    df = _make_grouped_fixture()

    folds = data.split_by_inchikey14(df, n_splits=5)

    all_val_idx = np.concatenate([val_idx for _, val_idx in folds])
    assert sorted(all_val_idx) == list(range(len(df)))
    assert len(all_val_idx) == len(df)  # each row validated exactly once


def test_split_by_inchikey14_is_deterministic_given_random_state():
    df = _make_grouped_fixture()

    folds_a = data.split_by_inchikey14(df, n_splits=5, random_state=42)
    folds_b = data.split_by_inchikey14(df, n_splits=5, random_state=42)

    for (train_a, val_a), (train_b, val_b) in zip(folds_a, folds_b):
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(val_a, val_b)


def test_save_output_writes_csv(tmp_path):
    path = tmp_path / "out.csv"
    df = pd.DataFrame({"molecule_id": ["m1"], "smiles": ["CCO"]})

    data.save_output(df, path)

    result = pd.read_csv(path)
    pd.testing.assert_frame_equal(result, df)
