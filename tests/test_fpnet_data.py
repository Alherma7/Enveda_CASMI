import pytest

from src import fpnet_data


def test_training_keys_removes_every_cohort():
    cohorts = {"tuning": ["A"], "report_a": ["B"], "report_b": ["C"]}
    assert fpnet_data.training_keys(["A", "B", "C", "D", "E"], cohorts) == {"D", "E"}


def test_assert_no_leak_fires_on_a_planted_key():
    fpnet_data.assert_no_leak({"D", "E"}, {"tuning": ["A"], "report_b": ["C"]})
    with pytest.raises(AssertionError, match="report_b"):
        fpnet_data.assert_no_leak({"D", "C"}, {"tuning": ["A"], "report_b": ["C"]})


def test_internal_split_is_disjoint_seeded_and_sized():
    keys = [f"K{i:03d}" for i in range(200)]
    train, val = fpnet_data.internal_split(keys, fraction=0.05, seed=1)
    assert len(val) == 10 and len(train) == 190
    assert not set(train) & set(val)
    assert fpnet_data.internal_split(keys, fraction=0.05, seed=1) == (train, val)


def test_cohorts_round_trip(tmp_path):
    cohorts = {"tuning": ["A"], "report_a": ["B"], "report_b": ["C"], "train": ["D"], "internal_val": ["E"]}
    fpnet_data.save_cohorts(tmp_path / "c.json", cohorts)
    assert fpnet_data.load_cohorts(tmp_path / "c.json") == cohorts


def test_all_keys_is_the_union_of_every_cohort():
    cohorts = {"tuning": ["A"], "report_a": ["B"], "report_b": ["C"], "train": ["D", "E"], "internal_val": ["F"]}
    assert fpnet_data.all_keys(cohorts) == {"A", "B", "C", "D", "E", "F"}
