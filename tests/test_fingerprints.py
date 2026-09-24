import numpy as np

from src import fingerprints


def test_full_fingerprint_length_determinism_and_bad_input():
    a = fingerprints.full_fingerprint("CCO")
    assert a.dtype == np.uint8 and a.shape == (fingerprints.N_FULL,) and fingerprints.N_FULL == 10407
    assert 0 < a.sum() < fingerprints.N_FULL
    assert np.array_equal(a, fingerprints.full_fingerprint("CCO"))
    assert not np.array_equal(a, fingerprints.full_fingerprint("CCCCO"))
    assert fingerprints.full_fingerprint("not a smiles") is None
    assert fingerprints.full_fingerprint("") is None


def test_select_bits_drops_constant_bits_and_meets_the_target():
    counts = np.array([0, 5, 10, 3, 10])  # bit 0 never set, bits 2 and 4 set in every structure
    assert fingerprints.select_bits(counts, n_structures=10, target=2).tolist() == [1, 3]
    counts = np.array([9, 8, 7, 6])
    assert fingerprints.select_bits(counts, n_structures=10, target=2).tolist() == [0, 1]
    assert len(fingerprints.select_bits(np.array([8, 8, 8]), n_structures=10, target=2)) <= 2


def test_bit_counts_over_selected_rows_in_chunks():
    dense = np.array([[1, 0, 1], [1, 1, 0], [0, 0, 1]], dtype=np.uint8)
    packed = np.packbits(dense, axis=1)
    counts = fingerprints.bit_counts(packed, np.array([0, 1, 2]), n_bits=3, chunk=2)
    assert counts.dtype == np.int64 and counts.tolist() == [2, 1, 2]
    assert fingerprints.bit_counts(packed, np.array([2]), n_bits=3).tolist() == [0, 0, 1]
