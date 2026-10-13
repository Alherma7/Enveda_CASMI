import numpy as np
import pandas as pd
import pytest

from src import channel2, simlib


def _library(tmp_path):
    frame = pd.DataFrame({
        "inchikey14": ["AAA", "BBB", "CCC"],
        "precursor_mz": [301.0, 301.0, 301.0],
        "ms2_mzs": [[100.0, 150.0], [100.0, 200.0], [120.0, 250.0]],
        "ms2_normalized_intensities": [[1.0, 0.5], [1.0, 0.5], [1.0, 0.5]],
    })
    frame.to_parquet(tmp_path / "lib.parquet")
    return simlib.SimLibrary.load(tmp_path / "lib.parquet")


def _rows(mode="positive", adduct="[M+H]+"):
    return pd.DataFrame({"ms2_mzs": [[100.0, 150.0]], "ms2_normalized_intensities": [[1.0, 0.5]],
                         "precursor_mz": [301.0], "ionization_mode": [mode], "adduct": [adduct]})


def test_term_is_centred_over_covered_candidates_and_zero_elsewhere(tmp_path):
    lib = _library(tmp_path)
    term = lib.term(np.array(["AAA", "BBB", "ZZZ", "CCC"], dtype=object), simlib.query_spectra(_rows()))
    assert term[2] == 0.0
    covered = term[[0, 1, 3]]
    assert abs(covered.mean()) < 1e-12 and covered[0] > covered[1] > covered[2]


def test_negative_queries_and_thin_coverage_give_no_term(tmp_path):
    lib = _library(tmp_path)
    keys = np.array(["AAA", "BBB"], dtype=object)
    assert not simlib.query_spectra(_rows("negative", "[M-H]-"))
    assert (lib.term(keys, simlib.query_spectra(_rows("negative", "[M-H]-"))) == 0).all()
    assert (lib.term(np.array(["AAA", "ZZZ"], dtype=object), simlib.query_spectra(_rows())) == 0).all()


def test_combined_score_adds_u_times_term_to_ungated_candidates_only():
    params = channel2.Channel2Params(w=16.0, gate_tau=0.8, v=0.0, u=8.0)
    lib = np.array([0.9, 0.1, 0.0])
    term = np.array([0.5, 0.5, -0.5])
    base = channel2.combined_score(lib, np.zeros(3), dataclasses_replace(params, u=0.0))
    out = channel2.combined_score(lib, np.zeros(3), params, sim_term=term)
    assert out[0] == base[0]                                  # gated: unchanged
    assert np.allclose(out[1:] - base[1:], [4.0, -4.0])


def dataclasses_replace(params, **kw):
    import dataclasses
    return dataclasses.replace(params, **kw)


def test_shipped_params_leave_the_term_off():
    assert channel2.SHIPPED_PARAMS.u == 0.0


def test_load_rejects_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        simlib.SimLibrary.load(tmp_path / "nope.parquet")


def _write(tmp_path, name, keys, peaks, polarity=None):
    frame = pd.DataFrame({"inchikey14": keys, "precursor_mz": [301.0] * len(keys), "ms2_mzs": peaks,
                          "ms2_normalized_intensities": [[1.0, 0.5]] * len(keys)})
    if polarity is not None:
        frame["polarity"] = polarity
    frame.to_parquet(tmp_path / name)
    return tmp_path / name


def _both(tmp_path):
    pos = _write(tmp_path, "pos.parquet", ["AAA", "BBB", "CCC"], [[100.0, 150.0], [100.0, 200.0], [120.0, 250.0]])
    neg = _write(tmp_path, "neg.parquet", ["BBB", "DDD"], [[80.0, 90.0], [80.0, 95.0]], polarity=-1.0)
    return pos, neg


def _mixed_rows():
    return pd.DataFrame({"ms2_mzs": [[100.0, 150.0], [80.0, 90.0]], "ms2_normalized_intensities": [[1.0, 0.5]] * 2,
                         "precursor_mz": [301.0, 299.0], "ionization_mode": ["positive", "negative"],
                         "adduct": ["[M+H]+", "[M-H]-"]})


def test_load_reads_the_polarity_column_and_rejects_mixed_ones(tmp_path):
    pos, neg = _both(tmp_path)
    assert simlib.SimLibrary.load(pos).polarity == 1.0 and simlib.SimLibrary.load(neg).polarity == -1.0
    bad = _write(tmp_path, "bad.parquet", ["AAA", "BBB"], [[100.0, 150.0]] * 2, polarity=[1.0, -1.0])
    with pytest.raises(ValueError):
        simlib.SimLibrary.load(bad)
    assert isinstance(simlib.load(pos), simlib.SimLibrary) and isinstance(simlib.load([pos]), simlib.SimLibrary)
    assert isinstance(simlib.load([pos, neg]), simlib.MultiLibrary) and len(simlib.load([pos, neg])) == 4


def test_query_spectra_keeps_the_requested_polarity():
    rows = _mixed_rows()
    assert len(simlib.query_spectra(rows)) == 1 and len(simlib.query_spectra(rows, -1.0)) == 1
    assert np.allclose(simlib.query_spectra(rows, -1.0)[0][0], [80.0, 90.0])


def test_multi_library_with_only_the_positive_library_matches_the_single_one(tmp_path):
    pos, _ = _both(tmp_path)
    single, multi = simlib.load(pos), simlib.MultiLibrary((simlib.load(pos),))
    keys = np.array(["AAA", "BBB", "ZZZ", "CCC"], dtype=object)
    for rows in (_rows(), _mixed_rows(), _rows("negative", "[M-H]-")):
        a, ca = single.term_and_coverage(keys, single.queries(rows))
        b, cb = multi.term_and_coverage(keys, multi.queries(rows))
        assert np.array_equal(a, b) and np.array_equal(ca, cb)


def test_negative_queries_score_against_the_negative_library_and_combine_by_max(tmp_path):
    pos, neg = _both(tmp_path)
    multi = simlib.load([pos, neg])
    keys = np.array(["AAA", "BBB", "CCC", "DDD", "ZZZ"], dtype=object)
    term, covered = multi.term_and_coverage(keys, multi.queries(_mixed_rows()))
    assert covered.tolist() == [True, True, True, True, False] and term[4] == 0.0
    p, _ = multi.libraries[0].similarities(keys, multi.libraries[0].queries(_mixed_rows()))
    n, _ = multi.libraries[1].similarities(keys, multi.libraries[1].queries(_mixed_rows()))
    raw = np.array([p[0], max(p[1], n[1]), p[2], n[3]])
    assert n[1] > p[1]                                        # BBB: the negative match wins
    assert np.allclose(term[:4], raw - raw.mean())


def test_negative_library_is_inert_without_negative_queries(tmp_path):
    pos, neg = _both(tmp_path)
    keys = np.array(["AAA", "BBB", "CCC", "DDD"], dtype=object)
    multi, single = simlib.load([pos, neg]), simlib.load(pos)
    term = multi.term(keys, multi.queries(_rows()))
    assert term[3] == 0.0 and np.array_equal(term, single.term(keys, single.queries(_rows())))
    only_neg = multi.term(keys, multi.queries(_rows("negative", "[M-H]-")))
    assert only_neg[0] == only_neg[2] == 0.0 and abs(only_neg[[1, 3]].sum()) < 1e-12


def test_simlib_fn_routes_queries_through_the_library(tmp_path):
    pos, neg = _both(tmp_path)
    multi = simlib.load([pos, neg])
    keys = np.array(["AAA", "BBB", "DDD"], dtype=object)
    expected = multi.term(keys, multi.queries(_mixed_rows()))
    assert np.array_equal(channel2._simlib_fn(multi, _mixed_rows())(keys), expected)


def test_zscore_standardizes_covered_candidates_and_zeroes_the_rest():
    z = simlib.zscore(np.array([0.2, np.nan, 0.6, 0.4]))
    assert z[1] == 0.0 and abs(z[[0, 2, 3]].mean()) < 1e-12 and abs(z[[0, 2, 3]].std() - 1.0) < 1e-12
    assert z[2] > z[3] > z[0]
    assert (simlib.zscore(np.array([0.5, np.nan])) == 0).all()          # one covered candidate
    assert (simlib.zscore(np.array([0.5, 0.5, np.nan])) == 0).all()     # no spread


def test_max_similarities_are_the_uncentred_values_behind_the_term(tmp_path):
    pos, neg = _both(tmp_path)
    keys = np.array(["AAA", "BBB", "CCC", "DDD", "ZZZ"], dtype=object)
    for library in (simlib.load(pos), simlib.load([pos, neg])):
        queries = library.queries(_mixed_rows())
        sims = library.max_similarities(keys, queries)
        assert np.isnan(sims[4]) and np.array_equal(simlib.centre(sims), library.term(keys, queries))
    assert np.isnan(simlib.load(pos).max_similarities(keys, simlib.load(pos).queries(_mixed_rows()))[3])
    assert not np.isnan(simlib.load([pos, neg]).max_similarities(keys, simlib.load([pos, neg]).queries(_mixed_rows()))[3])


def test_window_rerank_moves_only_the_window_and_keeps_the_rest_below_in_reference_order():
    reference = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    order = np.argsort(-reference)
    sims = np.array([0.1, 0.9, 0.2, 0.99, 0.99])
    out = simlib.window_rerank(reference, order, [(2.0, sims)], window=3)
    ranking = np.argsort(-out)
    assert ranking[0] == 1 and set(ranking[:3]) == {0, 1, 2}  # the simulator promotes 1 inside the window
    assert list(ranking[3:]) == [3, 4]  # outside it nothing moves, however similar
    np.testing.assert_allclose(out[[0, 1, 2]], reference[:3] + 2.0 * simlib.zscore(sims[:3]))


def test_window_rerank_without_window_or_without_coverage():
    reference = np.array([1.0, 3.0, 2.0])
    order = np.argsort(-reference)
    sims = np.array([0.9, 0.1, 0.5])
    np.testing.assert_allclose(simlib.window_rerank(reference, order, [(0.5, sims)]),
                               reference + 0.5 * simlib.zscore(sims))
    uncovered = np.full(3, np.nan)
    np.testing.assert_array_equal(np.argsort(-simlib.window_rerank(reference, order, [(0.5, uncovered)], window=2)),
                                  order)

