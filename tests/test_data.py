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


def _write_multi_row_group_parquet(path, n_rows=300, row_group_size=64):
    """A parquet file with several row groups and a variable-length list
    column — the shape `load_rows_by_position` has to stream."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    frame = pd.DataFrame(
        {
            "idx": np.arange(n_rows),
            "name": [f"row{i}" for i in range(n_rows)],
            "peaks": [np.arange(float(i % 5 + 1)) for i in range(n_rows)],
        }
    )
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), path,
                   row_group_size=row_group_size)
    return frame


def test_load_metadata_reads_only_the_requested_columns(tmp_path):
    path = tmp_path / "fixture.parquet"
    _write_multi_row_group_parquet(path)

    result = data.load_metadata(path, columns=["idx", "name"])

    assert list(result.columns) == ["idx", "name"]
    assert len(result) == 300


def test_load_rows_by_position_returns_exactly_those_rows(tmp_path):
    path = tmp_path / "fixture.parquet"
    expected = _write_multi_row_group_parquet(path)

    result = data.load_rows_by_position(path, [5, 70, 71, 299], columns=["idx", "name"])

    assert list(result["idx"]) == [5, 70, 71, 299]
    assert list(result["name"]) == list(expected.loc[[5, 70, 71, 299], "name"])


def test_load_rows_by_position_indexes_by_original_row_position(tmp_path):
    path = tmp_path / "fixture.parquet"
    _write_multi_row_group_parquet(path)

    result = data.load_rows_by_position(path, [130, 4, 4, 200], columns=["idx"])

    assert list(result.index) == [4, 130, 200]  # deduplicated and ascending
    assert list(result["idx"]) == [4, 130, 200]


def test_load_rows_by_position_preserves_variable_length_array_cells(tmp_path):
    path = tmp_path / "fixture.parquet"
    _write_multi_row_group_parquet(path)

    result = data.load_rows_by_position(path, [3, 199], columns=["peaks"])

    np.testing.assert_array_equal(result.loc[3, "peaks"], np.arange(4.0))
    np.testing.assert_array_equal(result.loc[199, "peaks"], np.arange(5.0))


def test_load_rows_by_position_matches_a_full_read(tmp_path):
    path = tmp_path / "fixture.parquet"
    _write_multi_row_group_parquet(path)
    wanted = [0, 1, 63, 64, 65, 128, 299]

    streamed = data.load_rows_by_position(path, wanted, columns=["idx", "name"])
    full = data.load_raw_data(path).loc[wanted, ["idx", "name"]]

    pd.testing.assert_frame_equal(streamed, full)


def test_load_rows_by_position_returns_an_empty_frame_for_no_rows(tmp_path):
    path = tmp_path / "fixture.parquet"
    _write_multi_row_group_parquet(path)

    result = data.load_rows_by_position(path, [], columns=["idx"])

    assert len(result) == 0
    assert list(result.columns) == ["idx"]


def _make_grouped_fixture():
    # 5 unique inchikey14 groups, with 2-5 rows each (mimics multiple spectra
    # per structure) — the exact scenario a row-level split would leak.
    rows = []
    for group_id, n_rows in zip(["G1", "G2", "G3", "G4", "G5"], [5, 4, 3, 2, 6]):
        for _ in range(n_rows):
            rows.append({"inchikey14": group_id, "value": np.random.rand()})
    return pd.DataFrame(rows)


def _make_grouped_fixture_many_groups():
    # 8 unique inchikey14 groups with n_splits=5: strictly more groups than
    # folds, so some folds must hold multiple groups and the group-to-fold
    # assignment can actually vary with the shuffle/random_state. A fixture
    # with exactly as many groups as folds (one group per fold either way)
    # can't distinguish a shuffled assignment from an unshuffled one.
    rows = []
    group_ids = ["G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8"]
    n_rows_per_group = [5, 4, 3, 2, 6, 3, 2, 4]
    for group_id, n_rows in zip(group_ids, n_rows_per_group):
        for _ in range(n_rows):
            rows.append({"inchikey14": group_id, "value": np.random.rand()})
    return pd.DataFrame(rows)


def _fold_group_assignment(df, folds):
    """Map each fold index to the frozenset of groups held out as validation."""
    return [
        frozenset(df.iloc[val_idx]["inchikey14"]) for _, val_idx in folds
    ]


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
    # Uses the many-groups fixture (8 groups, 5 folds): with exactly
    # 5 groups for 5 folds every group gets its own fold regardless of
    # random_state, so that fixture can't prove same-seed -> same-result
    # versus always-the-same-result-regardless-of-seed. More groups than
    # folds is required to make this a real proof.
    df = _make_grouped_fixture_many_groups()

    folds_a = data.split_by_inchikey14(df, n_splits=5, random_state=42)
    folds_b = data.split_by_inchikey14(df, n_splits=5, random_state=42)

    for (train_a, val_a), (train_b, val_b) in zip(folds_a, folds_b):
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(val_a, val_b)


def test_split_by_inchikey14_different_random_state_gives_different_assignment():
    # Regression test for a bug where random_state was inert: the previous
    # implementation shuffled row *positions* before calling GroupKFold.split,
    # which only reorders elements within a fold's returned index array and
    # never changes which group lands in which fold (GroupKFold's non-shuffle
    # bin-packing is order-independent). With a real shuffle, different
    # random_state values must produce different group-to-fold assignments
    # for at least one of several distinct seeds tried against this
    # many-groups fixture.
    df = _make_grouped_fixture_many_groups()

    baseline = _fold_group_assignment(
        df, data.split_by_inchikey14(df, n_splits=5, random_state=42)
    )

    found_difference = False
    for other_seed in (1, 999):
        other = _fold_group_assignment(
            df, data.split_by_inchikey14(df, n_splits=5, random_state=other_seed)
        )
        if set(baseline) != set(other):
            found_difference = True
            break

    assert found_difference, (
        "expected at least one alternate random_state to change the "
        "group-to-fold assignment relative to random_state=42"
    )


def test_split_by_inchikey14_is_fast_on_large_object_dtype_string_groups():
    # Regression test for a real incident: np.isin (used internally by
    # GroupKFold) falls back to an O(rows * groups_per_fold) Python-level
    # loop on numpy `object` dtype (which is what a pandas string column's
    # .to_numpy() produces -- boxed Python str, not numpy's native
    # fixed-width unicode). At this project's real scale (2.5M rows, ~275k
    # unique inchikey14) that took 3+ minutes for a single fold and was
    # the actual root cause of a multi-hour stall initially misdiagnosed as
    # a memory problem. This fixture is far smaller (50k rows, 5k groups)
    # but large enough that the O(n*m) fallback would take well over the
    # time budget below, while the fixed (factorize-based) implementation
    # finishes in a small fraction of it.
    import time

    rng = np.random.default_rng(0)
    n_groups = 5000
    group_ids = np.array([f"KEY{i:06d}ABCDEF"[:14] for i in range(n_groups)], dtype=object)
    groups = rng.choice(group_ids, size=50_000, replace=True)
    df = pd.DataFrame({"inchikey14": groups, "value": rng.random(len(groups))})
    assert df["inchikey14"].to_numpy().dtype == object

    start = time.time()
    folds = data.split_by_inchikey14(df, n_splits=5, random_state=42)
    elapsed = time.time() - start

    assert len(folds) == 5
    assert elapsed < 10.0, f"split_by_inchikey14 took {elapsed:.1f}s on object-dtype groups (regression)"


def test_save_output_writes_csv(tmp_path):
    path = tmp_path / "out.csv"
    df = pd.DataFrame({"molecule_id": ["m1"], "smiles": ["CCO"]})

    data.save_output(df, path)

    result = pd.read_csv(path)
    pd.testing.assert_frame_equal(result, df)
