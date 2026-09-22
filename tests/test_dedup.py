import numpy as np
import pytest

from src import dedup


def test_is_near_duplicate_identical_spectra_same_peak_count():
    mz = np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0])
    intensities = np.array([1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02])

    assert dedup.is_near_duplicate(mz, intensities, mz, intensities) is True


def test_is_near_duplicate_returns_none_below_min_peaks():
    short_mz = np.array([100.0, 200.0])
    short_intensities = np.array([1.0, 0.5])
    long_mz = np.arange(100.0, 100.0 + 10.0)
    long_intensities = np.ones(10)

    assert dedup.is_near_duplicate(short_mz, short_intensities, long_mz, long_intensities) is None


def test_is_near_duplicate_true_when_shorter_is_a_noise_trimmed_subset():
    long_mz = np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0])
    long_intensities = np.array([1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01])  # 800 is <1% extra
    short_mz = long_mz[:7]
    short_intensities = long_intensities[:7]

    assert dedup.is_near_duplicate(short_mz, short_intensities, long_mz, long_intensities) is True


def test_is_near_duplicate_false_when_matched_intensities_disagree():
    long_mz = np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0])
    long_intensities = np.array([1.0, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02])
    short_mz = long_mz.copy()
    short_intensities = long_intensities.copy()
    short_intensities[0] = 0.1  # matched peak intensity disagrees by far more than 0.02

    assert dedup.is_near_duplicate(short_mz, short_intensities, long_mz, long_intensities) is False


def test_is_near_duplicate_false_for_disjoint_spectra():
    mz1 = np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0])
    intensities1 = np.ones(7)
    mz2 = np.array([1100.0, 1200.0, 1300.0, 1400.0, 1500.0, 1600.0, 1700.0])
    intensities2 = np.ones(7)

    assert dedup.is_near_duplicate(mz1, intensities1, mz2, intensities2) is False


def test_is_near_duplicate_false_when_long_spectrum_has_too_much_extra_intensity():
    short_mz = np.array([100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0])
    short_intensities = np.ones(7)
    long_mz = np.concatenate([short_mz, [800.0]])
    long_intensities = np.concatenate([short_intensities, [10.0]])  # extra peak dominates the long spectrum

    assert dedup.is_near_duplicate(short_mz, short_intensities, long_mz, long_intensities) is False


def test_collision_energy_is_comparable_when_both_unknown():
    assert dedup.collision_energy_is_comparable(None, None) is True
    assert dedup.collision_energy_is_comparable(float("nan"), None) is True


def test_collision_energy_is_comparable_within_10ev():
    assert dedup.collision_energy_is_comparable(20.0, 28.0) is True
    assert dedup.collision_energy_is_comparable(20.0, 31.0) is False


def test_collision_energy_is_not_comparable_when_only_one_is_known():
    assert dedup.collision_energy_is_comparable(20.0, None) is False
    assert dedup.collision_energy_is_comparable(None, 20.0) is False
