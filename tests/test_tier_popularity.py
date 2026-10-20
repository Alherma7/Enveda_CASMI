import numpy as np

from src import tier_popularity as tp


def test_hashes_are_stable_and_distinguish_strings():
    a = tp.hashes(["CCO", "CCN", "CCO"])
    assert a.dtype == np.uint64
    assert a[0] == a[2] and a[0] != a[1]
    assert np.array_equal(tp.hashes(["CCO"]), a[:1])


def test_lookup_returns_the_row_of_each_matching_hash_and_minus_one_otherwise():
    index = tp.HashIndex(tp.hashes(["CCO", "CCN", "c1ccccc1"]))
    rows = index.lookup(tp.hashes(["c1ccccc1", "XYZ", "CCO"]))
    assert rows.tolist() == [2, -1, 0]
    assert index.lookup(np.zeros(0, dtype=np.uint64)).tolist() == []


def test_spread_gives_every_cid_sharing_a_key_the_row_of_the_matched_cid():
    # cids 1 and 2 matched tier rows 0 and 1 by SMILES; cid 3 shares cid 1's key (a stereoisomer); cid 4 has its own key
    cid_row = np.array([-1, 0, 1, -1, -1], dtype=np.int32)
    cid_key = np.array([0, 11, 22, 11, 33], dtype=np.uint64)  # 0 = no key
    assert tp.spread(cid_row, cid_key).tolist() == [-1, 0, 1, 0, -1]


def test_spread_keeps_the_first_row_when_two_rows_share_a_key():
    cid_row = np.array([5, 7], dtype=np.int32)
    cid_key = np.array([9, 9], dtype=np.uint64)
    assert tp.spread(cid_row, cid_key).tolist() == [5, 5]


def test_row_sums_add_the_counts_of_all_cids_of_a_row():
    cid_row = np.array([-1, 0, 1, 0, -1], dtype=np.int32)
    counts = np.array([7, 2, 5, 3, 1], dtype=np.uint32)
    assert tp.row_sums(cid_row, counts, n_rows=3).tolist() == [5, 5, 0]


def test_term_is_log1p_substances_plus_log1p_articles():
    out = tp.term(np.array([0, 9]), np.array([0, 1]))
    assert out.dtype == np.float16
    assert np.allclose(out.astype(float), [0.0, np.log(10) + np.log(2)], atol=1e-2)
