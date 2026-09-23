import numpy as np

from src import fastsim, similarity


def _random_clean_spectrum(rng, n_peaks):
    mz = np.sort(rng.uniform(50.0, 500.0, n_peaks))
    raw = rng.uniform(0.01, 1.0, n_peaks)
    return similarity.clean_spectrum(mz, raw)


def test_matches_reference_implementation_on_random_pairs():
    rng = np.random.default_rng(0)
    for _ in range(300):
        qmz, qp = _random_clean_spectrum(rng, int(rng.integers(1, 60)))
        rmz, rp = _random_clean_spectrum(rng, int(rng.integers(1, 60)))
        # make about half of the shorter spectrum's peaks coincide within tolerance,
        # so the merge branch is exercised, then restore ascending m/z order
        k = min(len(qmz), len(rmz)) // 2
        rmz = rmz.copy()
        rmz[:k] = qmz[:k] + rng.uniform(-0.005, 0.005, k)
        order = np.argsort(rmz)
        rmz, rp = rmz[order], rp[order]
        expected = similarity.entropy_similarity(qmz, qp, rmz, rp, 0.01)
        assert abs(fastsim.entropy_similarity_nb(qmz, qp, rmz, rp, 0.01, 0.0) - expected) < 1e-9


def test_shift_equals_reference_on_shifted_peaks():
    rng = np.random.default_rng(1)
    for _ in range(100):
        qmz, qp = _random_clean_spectrum(rng, 30)
        shift = float(rng.uniform(-150, 150))
        rmz = qmz - shift  # a perfect analog once shifted back
        expected = similarity.entropy_similarity(qmz, qp, rmz + shift, qp, 0.01)
        assert abs(fastsim.entropy_similarity_nb(qmz, qp, rmz, qp, 0.01, shift) - expected) < 1e-9


def test_empty_spectrum_scores_zero():
    empty = np.empty(0)
    one = np.array([100.0])
    assert fastsim.entropy_similarity_nb(empty, empty, one, one, 0.01, 0.0) == 0.0
    assert fastsim.entropy_similarity_nb(one, one, empty, empty, 0.01, 0.0) == 0.0


def test_pack_spectra_round_trips_and_handles_empty_rows():
    store = fastsim.pack_spectra(
        [np.array([1.0, 2.0]), np.empty(0), np.array([3.0])],
        [np.array([0.5, 0.5]), np.empty(0), np.array([1.0])],
    )
    assert len(store) == 3
    assert store.offsets.tolist() == [0, 2, 2, 3]
    assert store.mz.tolist() == [1.0, 2.0, 3.0]
    assert len(fastsim.pack_spectra([], []).mz) == 0


def test_score_many_takes_max_of_plain_and_shifted_and_skips_empty():
    qmz = np.array([100.0, 150.0])
    qp = np.array([0.5, 0.5])
    store = fastsim.pack_spectra(
        [np.array([100.0, 150.0]), np.array([86.0, 136.0]), np.empty(0)],
        [np.array([0.5, 0.5]), np.array([0.5, 0.5]), np.empty(0)],
    )
    scores = fastsim.score_many(qmz, qp, store, np.array([0, 1, 2]), np.array([0.0, 14.0, 5.0]))
    assert np.isclose(scores[0], 1.0)
    assert np.isclose(scores[1], 1.0)  # identical once shifted by +14
    assert scores[2] == 0.0
    unshifted = fastsim.score_many(qmz, qp, store, np.array([1]))
    assert unshifted[0] < 0.1


def test_score_many_matches_single_calls():
    rng = np.random.default_rng(2)
    refs = [_random_clean_spectrum(rng, int(rng.integers(1, 40))) for _ in range(50)]
    store = fastsim.pack_spectra([r[0] for r in refs], [r[1] for r in refs])
    qmz, qp = _random_clean_spectrum(rng, 25)
    shifts = rng.uniform(-50, 50, 50)
    batch = fastsim.score_many(qmz, qp, store, np.arange(50), shifts)
    for k, (rmz, rp) in enumerate(refs):
        plain = similarity.entropy_similarity(qmz, qp, rmz, rp, 0.01)
        shifted = similarity.entropy_similarity(qmz, qp, rmz + shifts[k], rp, 0.01)
        assert abs(batch[k] - max(plain, shifted)) < 1e-9
