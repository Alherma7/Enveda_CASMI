import dataclasses
import time

import numpy as np
import pandas as pd

from src import analogs, channel2, class2eval, config, fastsim
from src import pool as pool_mod

PROTON = config.ADDUCTS["[M+H]+"][2]


def _meta():
    return pd.DataFrame(
        {
            "ingest_lib": ["riken", "riken", "gnps", "enveda-np-examples", "mona", "enveda-180"],
            "inchikey14": ["A", "A", "B", "B", "C", "D"],
            "adduct": ["[M+H]+"] * 6,
            "precursor_mz": [100.0 + PROTON] * 6,
            "num_peaks": [3] * 6,
        }
    )


def test_cohorts_keep_report_structures_out_of_tuning():
    meta = _meta()
    assert class2eval.report_cohort(meta) == ["B"]
    assert class2eval.tuning_cohort(meta, n=10) == ["A", "C"]  # B excluded, D not an NP library


def test_sample_query_rows_respects_counts_and_availability():
    meta = pd.DataFrame(
        {
            "inchikey14": ["A"] * 5 + ["B"],
            "adduct": ["[M+H]+"] * 5 + ["[M+2H]2+"],
            "precursor_mz": [101.0] * 6,
        }
    )
    rows = class2eval.sample_query_rows(meta, meta.index, np.array([3]), seed=0)
    assert len(rows) == 3 and set(meta.loc[rows, "inchikey14"]) == {"A"}  # B has no valid adduct
    rows = class2eval.sample_query_rows(meta, meta.index, np.array([9]), seed=0)
    assert len(rows) == 5


def test_sample_query_rows_without_counts_keeps_every_valid_spectrum():
    meta = pd.DataFrame({"inchikey14": ["A"] * 5 + ["B"] * 2, "adduct": ["[M+H]+"] * 6 + ["[M+2H]2+"],
                         "precursor_mz": [101.0] * 7})
    rows = class2eval.sample_query_rows(meta, meta.index, None, seed=0)
    assert rows.tolist() == [0, 1, 2, 3, 4, 5]  # all valid rows, B's invalid adduct dropped


def test_reciprocal_rank_by_key():
    assert class2eval.reciprocal_rank_by_key(["X", "T"], "T") == 0.5
    assert class2eval.reciprocal_rank_by_key(["X"] * 25 + ["T"], "T") == 0.0
    assert class2eval.reciprocal_rank_by_key([], "T") == 0.0


def _tiny_pool(tmp_path, keys, sources, masses):
    frame = pd.DataFrame({"inchikey14": keys, "smiles": keys, "neutral_mass": masses, "source": sources})
    fps = np.zeros((len(keys), 256), np.uint8)
    pool_mod.save_pool(frame, fps, tmp_path)
    return pool_mod.load_pool(tmp_path)


def test_pool_exclusions_only_keeps_coconut_truths(tmp_path):
    pool = _tiny_pool(tmp_path, ["T1", "T2"], ["coconut", "train"], [1.0, 2.0])
    assert class2eval.pool_exclusions({"T1", "T2", "T3"}, pool) == frozenset({"T2", "T3"})


def test_check_no_leaks_flags_both_routes_and_is_fast_on_object_keys():
    held = {f"K{i}" for i in range(50_000)}
    keys = np.array([f"R{i}" for i in range(50_000)] + ["K7"], dtype=object)
    index = analogs.AnalogIndex(keys, np.zeros(len(keys)), fastsim.pack_spectra([], []), np.zeros((len(keys), 256), np.uint8))
    start = time.perf_counter()
    result = class2eval.check_no_leaks({"K1": [("K1", 0.9)], "K2": [("R3", 0.8)]}, index, held)
    assert time.perf_counter() - start < 2.0
    assert result["lib_leaks"] == ["K1"]
    assert result["analog_leaks"] == ["K7"]


def test_score_arms_padding_table_must_not_contain_truth(tmp_path):
    pool = _tiny_pool(tmp_path, ["T", "X"], ["train", "coconut"], [100.0, 100.0002])
    index = analogs.AnalogIndex(np.empty(0, object), np.empty(0), fastsim.pack_spectra([], []), np.empty((0, 256), np.uint8))
    evidence = {"T": channel2.MoleculeEvidence(100.0, pool_mod.window(pool, 100.0, 8.5), np.empty(0, np.int64), np.empty(0))}
    padding = pd.DataFrame({"inchikey14": ["X", "T"], "neutral_mass": [100.0002, 100.0]})
    exclude = frozenset({"T"})
    result = class2eval.score_arms(evidence, {}, pool, index, channel2.Channel2Params(), padding, exclude)
    assert set(result["arm"]) == {"channel1", "mass_only", "channel2"}
    assert (result["rr"] == 0.0).all()  # T excluded from the pool AND from padding


def test_gate_requires_ci_above_zero_and_mean_above_floor():
    rows = []
    for i in range(200):
        rows.append({"molecule": f"m{i}", "arm": "channel1", "rr": 0.1})
        rows.append({"molecule": f"m{i}", "arm": "channel2", "rr": 0.1 + (0.05 if i % 2 else 0.03)})
    result = class2eval.gate(pd.DataFrame(rows))
    assert result["passed"] and result["ci_low"] > 0 and abs(result["mean"] - 0.04) < 1e-9
    tiny = pd.DataFrame(rows).assign(rr=lambda f: np.where(f["arm"] == "channel2", f["rr"] - 0.035, f["rr"]))
    assert not class2eval.gate(tiny)["passed"]  # mean 0.005 < noise floor


def _fp_bits(bits):
    dense = np.zeros(2048, dtype=np.uint8)
    dense[list(bits)] = 1
    return np.packbits(dense)


def test_fast_channel2_rr_matches_score_arms_across_params(tmp_path):
    # pool: truth T and decoys D1, D2 at one mass; analogs A1 (like T) and A2 (like D1)
    frame = pd.DataFrame(
        {
            "inchikey14": ["A1", "A2", "T", "D1", "D2"],
            "smiles": ["a1", "a2", "t", "d1", "d2"],
            "neutral_mass": [150.0, 260.0, 200.0, 200.0001, 200.0003],
            "source": ["train", "train", "coconut", "coconut", "coconut"],
        }
    )
    fps = np.stack([_fp_bits({1, 2, 3}), _fp_bits({7, 8}), _fp_bits({1, 2, 3, 4}), _fp_bits({7, 8, 9}), _fp_bits({20})])
    pool_mod.save_pool(frame, fps, tmp_path)
    pool = pool_mod.load_pool(tmp_path)
    index = analogs.AnalogIndex(
        np.array(["A1", "A2"], dtype=object),
        np.array([150.0, 260.0]),
        fastsim.pack_spectra([np.array([1.0]), np.array([1.0])], [np.array([1.0]), np.array([1.0])]),
        pool.fingerprints[[pool.row_of["A1"], pool.row_of["A2"]]],
    )
    ev = channel2.MoleculeEvidence(
        200.0, pool_mod.window(pool, 200.0, 8.5), np.array([1, 0], dtype=np.int64), np.array([0.9, 0.6])
    )
    evidence = {"T": ev}
    lib = {"T": [("D2", 0.3), ("A2", 0.25)]}  # A2 (260 Da) is a library hit outside the ppm window
    padding = pd.DataFrame({"inchikey14": ["X"], "neutral_mass": [200.0]})
    prepared = class2eval.prepare_molecules(evidence, lib, pool, index, frozenset())
    for params in [
        channel2.Channel2Params(),
        channel2.Channel2Params(w=0.1, sim_power=1.0),
        channel2.Channel2Params(analog_window_da=55.0),
        channel2.Channel2Params(n_analog=1, sim_power=6.0, w=4.0),
        channel2.Channel2Params(n_analog=1, sim_power=6.0, w=4.0, gate_tau=0.2),  # D2's 0.3 hit is gated
        channel2.Channel2Params(gate_tau=0.5),  # gate never fires
        channel2.Channel2Params(gate_tau=1e-9, w=16.0),  # every library hit first
    ]:
        slow = class2eval.score_arms(evidence, lib, pool, index, params, padding, frozenset())
        expected = slow.loc[slow["arm"] == "channel2", "rr"].to_numpy()
        assert np.allclose(class2eval.channel2_rr(prepared, params), expected), params


def test_prepare_molecules_truth_outside_candidates_scores_zero(tmp_path):
    pool = _tiny_pool(tmp_path, ["T", "X"], ["train", "coconut"], [100.0, 100.0002])
    index = analogs.AnalogIndex(np.empty(0, object), np.empty(0), fastsim.pack_spectra([], []), np.empty((0, 256), np.uint8))
    evidence = {"T": channel2.MoleculeEvidence(100.0, pool_mod.window(pool, 100.0, 8.5), np.empty(0, np.int64), np.empty(0))}
    prepared = class2eval.prepare_molecules(evidence, {}, pool, index, frozenset({"T"}))
    assert class2eval.channel2_rr(prepared, channel2.Channel2Params()).tolist() == [0.0]


def test_class1_split_queries_one_library_and_keeps_the_others_as_reference():
    meta = pd.DataFrame(
        {
            "ingest_lib": ["riken", "riken", "gnps", "enveda-180", "mona", "mona"],
            "inchikey14": ["A", "A", "A", "A", "B", "C"],
            "adduct": ["[M+H]+"] * 6,
            "precursor_mz": [101.0] * 6,
        }
    )
    keys, query_rows, keep_ref = class2eval.class1_split(meta, ["A", "B"])
    assert keys == ["A"]  # B is measured by one library only: no Class-1 reference exists
    assert query_rows.tolist() == [0, 1]  # riken has most of A's tuning-library rows
    assert keep_ref.tolist() == [False, False, True, True, True, True]


def test_channel1_rr_follows_evidence_order():
    evidence = {"T1": None, "T2": None, "T3": None}
    lib = {"T1": [("X", 0.9), ("T1", 0.8)], "T2": [("T2", 0.99)]}
    assert class2eval.channel1_rr(evidence, lib).tolist() == [0.5, 1.0, 0.0]


def test_dedup_class1_references_removes_reuploads_and_drops_molecules_left_without_one():
    base_mz = np.array([50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0])
    base_int = np.array([1.0, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    other_mz = base_mz + 3.3  # a genuine second measurement: different peaks
    meta = pd.DataFrame(
        {
            "ingest_lib": ["riken", "gnps", "mona", "riken", "gnps"],
            "inchikey14": ["A", "A", "A", "B", "B"],
            "adduct": ["[M+H]+"] * 5,
            "precursor_mz": [101.0] * 5,
        }
    )
    spectra = pd.DataFrame(
        {
            "ms2_mzs": [base_mz, base_mz + 1e-4, other_mz, base_mz, base_mz],
            "ms2_normalized_intensities": [base_int] * 5,
        }
    )
    keys, query_rows, keep_ref = class2eval.class1_split(meta, ["A", "B"])
    assert keys == ["A", "B"] and query_rows.tolist() == [1, 4]  # ties: gnps before riken
    kept, query_rows, keep_ref, stats = class2eval.dedup_class1_references(
        meta, keys, query_rows, keep_ref, lambda rows: spectra.loc[rows]
    )
    assert kept == ["A"]  # B's only reference is a re-upload of its query
    assert query_rows.tolist() == [1]
    assert keep_ref.tolist() == [False, False, True, False, False]
    assert stats["duplicates_removed"] == 2 and stats["molecules_dropped"] == 1


def test_dedup_class1_references_caps_hub_rows_and_unchecked_references_leave():
    n = 6
    meta = pd.DataFrame(
        {
            "ingest_lib": ["riken"] * n + ["gnps"] * n,
            "inchikey14": ["A"] * (2 * n),
            "adduct": ["[M+H]+"] * (2 * n),
            "precursor_mz": [101.0] * (2 * n),
        }
    )
    rng = np.random.default_rng(0)
    spectra = pd.DataFrame(
        {
            "ms2_mzs": [np.sort(rng.uniform(50, 500, 8)) for _ in range(2 * n)],
            "ms2_normalized_intensities": [np.linspace(1.0, 0.1, 8)] * (2 * n),
        }
    )
    keys, query_rows, keep_ref = class2eval.class1_split(meta, ["A"])
    kept, query_rows, keep_ref, stats = class2eval.dedup_class1_references(
        meta, keys, query_rows, keep_ref, lambda rows: spectra.loc[rows], max_rows_per_side=2
    )
    assert kept == ["A"] and len(query_rows) == 2
    assert keep_ref.sum() == 2 and stats["references_checked"] == 2


def test_report_b_cohort_keeps_single_library_coconut_structures_only(tmp_path):
    meta = pd.DataFrame(
        {
            "inchikey14": ["S1", "S1", "S2", "S3", "S3", "S4", "S5", "S6"],
            "ingest_lib": ["riken", "riken", "gnps", "riken", "mona", "massbank", "msdial", "mona"],
        }
    )
    pool = _tiny_pool(tmp_path, ["S1", "S2", "S3", "S4", "S5", "S6"],
                      ["coconut", "coconut", "coconut", "train", "coconut", "coconut"],
                      [100.0, 101.0, 102.0, 103.0, 104.0, 105.0])
    # S2: gnps; S3: two libraries; S4: not in COCONUT; S5: excluded; S1 and S6 eligible
    assert class2eval.report_b_cohort(meta, pool, exclude={"S5"}, n=10) == ["S1", "S6"]
    one = class2eval.report_b_cohort(meta, pool, exclude={"S5"}, n=1, seed=3)
    assert len(one) == 1 and one[0] in {"S1", "S6"}
    assert class2eval.report_b_cohort(meta, pool, exclude={"S5"}, n=1, seed=3) == one


def test_fast_channel2_rr_matches_score_arms_with_the_fpnet_term(tmp_path):
    frame = pd.DataFrame(
        {
            "inchikey14": ["A1", "A2", "T", "D1", "D2"],
            "smiles": ["a1", "a2", "t", "d1", "d2"],
            "neutral_mass": [150.0, 260.0, 200.0, 200.0001, 200.0003],
            "source": ["train", "train", "coconut", "coconut", "coconut"],
        }
    )
    fps = np.stack([_fp_bits({1, 2, 3}), _fp_bits({7, 8}), _fp_bits({1, 2, 3, 4}), _fp_bits({7, 8, 9}), _fp_bits({20})])
    pool_mod.save_pool(frame, fps, tmp_path)
    pool = pool_mod.load_pool(tmp_path)
    index = analogs.AnalogIndex(
        np.array(["A1", "A2"], dtype=object), np.array([150.0, 260.0]),
        fastsim.pack_spectra([np.array([1.0]), np.array([1.0])], [np.array([1.0]), np.array([1.0])]),
        pool.fingerprints[[pool.row_of["A1"], pool.row_of["A2"]]],
    )
    ev = channel2.MoleculeEvidence(200.0, pool_mod.window(pool, 200.0, 8.5), np.array([1, 0], dtype=np.int64), np.array([0.9, 0.6]))
    evidence = {"T": ev, "U": ev}
    lib = {"T": [("D2", 0.3), ("A2", 0.25)], "U": []}
    rng = np.random.default_rng(0)
    fp_packed = np.packbits(rng.integers(0, 2, size=(5, 12)).astype(np.uint8), axis=1)
    fp_logits = {"T": rng.normal(size=12).astype(np.float32), "U": None}
    padding = pd.DataFrame({"inchikey14": ["X"], "neutral_mass": [200.0]})
    prepared = class2eval.prepare_molecules(evidence, lib, pool, index, frozenset(), fp_logits, fp_packed)
    for params in [
        channel2.Channel2Params(v=0.0, w=4.0),
        channel2.Channel2Params(v=0.5, w=4.0),
        channel2.Channel2Params(v=8.0, w=1.0, sim_power=1.0),
        channel2.Channel2Params(v=8.0, w=16.0, gate_tau=0.2),
    ]:
        slow = class2eval.score_arms(evidence, lib, pool, index, params, padding, frozenset(), fp_logits, fp_packed)
        expected = slow.loc[slow["arm"] == "channel2", "rr"].to_numpy()
        assert np.allclose(class2eval.channel2_rr(prepared, params), expected), params


def test_max_tanimoto_and_strata():
    q = np.stack([_fp_bits({1, 2}), _fp_bits({9})])
    ref = np.stack([_fp_bits({1, 2, 3, 4}), _fp_bits({1, 2}), _fp_bits({5})])
    assert np.allclose(class2eval.max_tanimoto_to(q, ref, chunk=2, batch=1), [1.0, 0.0])
    assert class2eval.tanimoto_stratum(np.array([0.1, 0.5, 0.7, 0.85, 1.0])).tolist() == ["<0.5", "0.5-0.7", "0.7-0.85", ">=0.85", ">=0.85"]


def test_choose_v_prefers_the_smallest_v_not_significantly_worse():
    n = 400
    rng = np.random.default_rng(0)
    base = rng.uniform(0, 1, n)
    wiggle = np.tile([1.0, -1.0], n // 2)  # zero-mean per-molecule noise, so paired CIs are not degenerate
    rr = {0.0: base, 1.0: base + 0.10 + 0.05 * wiggle, 2.0: base + 0.1001, 4.0: base + 0.2}
    # v=4 best but fails the Class-1 floor; v=2 is the admissible best; v=1 is not significantly worse -> 1
    assert class2eval.choose_v(rr, {0.0: 0.0, 1.0: -0.001, 2.0: -0.002, 4.0: -0.01}) == 1.0
    # FPNet adds nothing: v=0 is not significantly worse than the best -> 0 (B negative)
    flat = {0.0: base, 1.0: base + 0.001 * wiggle}
    assert class2eval.choose_v(flat, {0.0: 0.0, 1.0: 0.0}) == 0.0
    # a clear, consistent gain is kept
    assert class2eval.choose_v({0.0: base, 1.0: base + 0.05}, {0.0: 0.0, 1.0: 0.0}) == 1.0


def test_prepare_molecules_mist_fns_feed_channel2_rr(tmp_path):
    frame = pd.DataFrame({"inchikey14": ["A1", "T", "D1"], "smiles": ["a1", "t", "d1"],
                          "neutral_mass": [150.0, 200.0, 200.0001], "source": ["train", "coconut", "coconut"]})
    fps = np.stack([_fp_bits({1, 2, 3}), _fp_bits({1, 2, 3, 4}), _fp_bits({7, 8, 9})])
    pool_mod.save_pool(frame, fps, tmp_path)
    pool = pool_mod.load_pool(tmp_path)
    index = analogs.AnalogIndex(np.array(["A1"], dtype=object), np.array([150.0]),
                                fastsim.pack_spectra([np.array([1.0])], [np.array([1.0])]),
                                pool.fingerprints[[pool.row_of["A1"]]])
    ev = channel2.MoleculeEvidence(200.0, pool_mod.window(pool, 200.0, 8.5), np.array([0], dtype=np.int64), np.array([0.9]))
    fp_packed = np.packbits(np.array([[0, 0], [0, 1], [1, 0]], np.uint8), axis=1)  # A1, T, D1
    fp_logits = {"T": np.array([5.0, -5.0], np.float32)}  # favours D1
    params = dataclasses.replace(channel2.SHIPPED_PARAMS, w=0.0)
    plain = class2eval.prepare_molecules({"T": ev}, {}, pool, index, frozenset(), fp_logits, fp_packed)
    none = class2eval.prepare_molecules({"T": ev}, {}, pool, index, frozenset(), fp_logits, fp_packed,
                                        mist_fns={"T": lambda cand: None})
    assert none[0].mist is None
    assert np.array_equal(class2eval.channel2_rr(none, params), class2eval.channel2_rr(plain, params))
    assert class2eval.channel2_rr(plain, params).tolist() == [0.5]  # D1 first
    likes_t = {"T": lambda cand: np.where(pool.inchikey14[cand] == "T", 1.0, 0.0)}
    mixed = class2eval.prepare_molecules({"T": ev}, {}, pool, index, frozenset(), fp_logits, fp_packed, mist_fns=likes_t)
    assert class2eval.channel2_rr(mixed, params).tolist() == [1.0]  # tie on the mean z, T wins on mass error
