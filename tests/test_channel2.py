import dataclasses

import numpy as np
import pandas as pd
import pytest

from src import analogs, channel2, config
from src import pool as pool_mod

PROTON = config.ADDUCTS["[M+H]+"][2]


def _fp(bits):
    dense = np.zeros(2048, dtype=np.uint8)
    dense[list(bits)] = 1
    return np.packbits(dense)


def _setup(tmp_path):
    # candidates X and Y share mass 200; analog R (mass 186, -CH2) looks like X
    frame = pd.DataFrame(
        {
            "inchikey14": ["R", "X", "Y"],
            "smiles": ["R", "X", "Y"],
            "neutral_mass": [186.0, 200.0, 200.0005],
            "source": ["train", "coconut", "coconut"],
        }
    )
    fps = np.stack([_fp({1, 2, 3}), _fp({1, 2, 3, 4}), _fp({9})])
    pool_mod.save_pool(frame, fps, tmp_path)
    pool = pool_mod.load_pool(tmp_path)
    rep_df = pd.DataFrame(
        {
            "inchikey14": ["R"],
            "precursor_mz": [186.0 + PROTON],
            "adduct": ["[M+H]+"],
            "ms2_mzs": [np.array([60.0, 90.0])],
            "ms2_normalized_intensities": [np.array([1.0, 0.5])],
        }
    )
    index = analogs.build_analog_index(rep_df, pool)
    query = pd.DataFrame(
        {
            "molecule_id": ["m1"],
            "precursor_mz": [200.0 + PROTON],
            "adduct": ["[M+H]+"],
            "ms2_mzs": [np.array([74.0, 104.0])],  # R's peaks shifted +14
            "ms2_normalized_intensities": [np.array([1.0, 0.5])],
        }
    )
    return pool, index, query


def test_analog_evidence_ranks_the_analog_like_candidate_first(tmp_path):
    pool, index, query = _setup(tmp_path)
    ranked = channel2.predict_channel2(query, pool, index, {}, channel2.Channel2Params())
    assert ranked["m1"][:2] == ["X", "Y"]


def test_library_hit_can_outrank_analog_evidence(tmp_path):
    pool, index, query = _setup(tmp_path)
    ranked = channel2.predict_channel2(query, pool, index, {"m1": [("Y", 0.99)]}, channel2.Channel2Params(w=0.5))
    assert ranked["m1"][0] == "Y"


def test_exclude_removes_candidates(tmp_path):
    pool, index, query = _setup(tmp_path)
    ranked = channel2.predict_channel2(query, pool, index, {}, channel2.Channel2Params(), exclude=frozenset({"X"}))
    assert "X" not in ranked["m1"]


def test_no_analogs_falls_back_to_mass_error(tmp_path):
    pool, index, query = _setup(tmp_path)
    params = channel2.Channel2Params(analog_window_da=1.0)  # R is 14 Da away: no analogs
    ranked = channel2.predict_channel2(query, pool, index, {}, params)
    assert ranked["m1"] == ["X", "Y"]  # X has the smaller mass error


def test_molecule_without_usable_spectrum_gets_empty_list(tmp_path):
    pool, index, query = _setup(tmp_path)
    query.loc[0, "adduct"] = "[M+2H]2+"  # not in config.ADDUCTS
    ranked = channel2.predict_channel2(query, pool, index, {}, channel2.Channel2Params())
    assert ranked["m1"] == []


def test_analog_scores_power_and_empty():
    cand = np.stack([_fp({1, 2}), _fp({7})])
    ana = np.stack([_fp({1, 2})])
    scores = channel2.analog_scores(cand, ana, np.array([0.5]), sim_power=2.0)
    assert np.allclose(scores, [0.25, 0.0])
    assert np.allclose(channel2.analog_scores(cand, np.empty((0, 256), np.uint8), np.empty(0), 4.0), [0.0, 0.0])


def test_confidence_gate_keeps_confident_library_hits_on_top(tmp_path):
    pool, index, query = _setup(tmp_path)
    lib = {"m1": [("Y", 0.9)]}
    # without the gate, strong analog evidence (w=4) puts X above the library hit
    ungated = channel2.predict_channel2(query, pool, index, lib, channel2.Channel2Params(w=4.0))
    assert ungated["m1"][0] == "X"
    gated = channel2.predict_channel2(query, pool, index, lib, channel2.Channel2Params(w=4.0, gate_tau=0.8))
    assert gated["m1"][0] == "Y"
    below = channel2.predict_channel2(query, pool, index, lib, channel2.Channel2Params(w=4.0, gate_tau=0.95))
    assert below["m1"][0] == "X"  # 0.9 < tau: the gate does not fire


def test_library_hits_outside_the_ppm_window_stay_candidates(tmp_path):
    # R (186 Da) is 14 Da from the query's mass, far outside ±8.5 ppm, but Channel 1
    # matched it (an imprecise precursor label); Channel 2 must not drop it
    pool, index, query = _setup(tmp_path)
    ranked = channel2.predict_channel2(query, pool, index, {"m1": [("R", 0.95)]}, channel2.Channel2Params(gate_tau=0.9))
    assert ranked["m1"][0] == "R"
    assert set(ranked["m1"]) == {"R", "X", "Y"}


def test_standardize_edge_cases():
    assert channel2.standardize(np.array([3.0])).tolist() == [0.0]
    assert channel2.standardize(np.array([2.0, 2.0, 2.0])).tolist() == [0.0, 0.0, 0.0]
    out = channel2.standardize(np.array([1.0, 2.0, 3.0]))
    assert np.isclose(out.mean(), 0.0) and np.isclose(out.std(), 1.0)
    assert channel2.standardize(np.zeros(0)).shape == (0,)


def test_fpnet_term_reorders_only_when_v_is_positive(tmp_path):
    pool, index, query = _setup(tmp_path)
    fp_packed = np.packbits(np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 1, 1]], np.uint8), axis=1)  # R, X, Y
    z = np.array([-5.0, 5.0, 5.0, 5.0], np.float32)  # favours Y's bits
    base = channel2.Channel2Params(w=1.0)
    evidence = channel2.gather_evidence(query, pool, index, base)
    assert channel2.rank_evidence(evidence, pool, index, {}, base, z=z, fp_packed=fp_packed)[0] == "X"
    tilted = channel2.Channel2Params(w=1.0, v=10.0)
    assert channel2.rank_evidence(evidence, pool, index, {}, tilted, z=z, fp_packed=fp_packed)[0] == "Y"
    assert channel2.rank_evidence(evidence, pool, index, {}, tilted, z=None, fp_packed=fp_packed)[0] == "X"
    gated = channel2.Channel2Params(w=1.0, v=10.0, gate_tau=0.5)
    assert channel2.rank_evidence(evidence, pool, index, {"X": 0.9}, gated, z=z, fp_packed=fp_packed)[0] == "X"


def test_fp_term_is_off_when_the_best_library_score_reaches_fp_max_lib():
    lib = np.array([0.6, 0.0, 0.0])
    analog = np.zeros(3)
    fp_z = np.array([-1.0, 5.0, 0.0])
    on = channel2.Channel2Params(w=16.0, gate_tau=0.8, v=1.0)
    off = dataclasses.replace(on, fp_max_lib=0.5)
    assert np.argmax(channel2.combined_score(lib, analog, on, fp_z)) == 1
    assert np.argmax(channel2.combined_score(lib, analog, off, fp_z)) == 0


def test_candidate_arrays_match_the_formula_inputs(tmp_path):
    pool, index, query = _setup(tmp_path)
    params = channel2.Channel2Params()
    evidence = channel2.gather_evidence(query, pool, index, params)
    arrays = channel2.candidate_arrays(evidence, pool, index, {"Y": 0.3}, params)
    assert arrays.keys.tolist() == ["X", "Y"]
    assert arrays.lib.tolist() == [0.0, 0.3]
    assert arrays.tanimoto.shape == (2, 1) and arrays.fp is None
    expected = channel2.analog_scores(pool.fingerprints[[1, 2]], index.fingerprints, evidence.analog_sims, params.sim_power)
    assert np.allclose((arrays.tanimoto * arrays.analog_sims ** params.sim_power).max(axis=1), expected)
    assert np.allclose(arrays.mass_error, np.abs(pool.neutral_mass[[1, 2]] - evidence.target_mass))


def test_candidate_arrays_keep_library_hits_outside_the_window_and_no_analogs(tmp_path):
    pool, index, query = _setup(tmp_path)
    params = channel2.Channel2Params(analog_window_da=1.0)  # R is 14 Da away: no analog
    evidence = channel2.gather_evidence(query, pool, index, params)
    arrays = channel2.candidate_arrays(evidence, pool, index, {"R": 0.95}, params)
    assert set(arrays.keys) == {"R", "X", "Y"}
    assert arrays.tanimoto.shape == (3, 0) and arrays.analog_sims.shape == (0,)


def test_candidate_arrays_fp_scores(tmp_path):
    pool, index, query = _setup(tmp_path)
    fp_packed = np.packbits(np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 1, 1]], np.uint8), axis=1)
    z = np.array([-5.0, 5.0, 5.0, 5.0], np.float32)
    params = channel2.Channel2Params()
    evidence = channel2.gather_evidence(query, pool, index, params)
    arrays = channel2.candidate_arrays(evidence, pool, index, {}, params, z=z, fp_packed=fp_packed)
    assert arrays.fp.tolist() == [-5.0, 15.0]


def _fp_model():
    from src import ranker
    from tests.test_ranker import synthetic
    return ranker.train(synthetic(seed=0), num_boost_round=50)


def test_model_path_reorders_by_the_model_and_keeps_the_gate(tmp_path):
    pool, index, query = _setup(tmp_path)
    fp_packed = np.packbits(np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 1, 1]], np.uint8), axis=1)  # R, X, Y
    z = np.array([-5.0, 5.0, 5.0, 5.0], np.float32)  # Y's f.z = 15, X's = -5
    params = channel2.Channel2Params(w=1.0, gate_tau=0.5)
    evidence = channel2.gather_evidence(query, pool, index, params)
    model = _fp_model()  # learned: high fp_raw = truth
    formula = channel2.rank_evidence(evidence, pool, index, {}, params, z=z, fp_packed=fp_packed)
    assert formula[0] == "X"  # v = 0: analog evidence decides
    learned = channel2.rank_evidence(evidence, pool, index, {}, params, z=z, fp_packed=fp_packed, model=model, n_spectra=1)
    assert learned[0] == "Y" and set(learned) == set(formula)
    gated = channel2.rank_evidence(evidence, pool, index, {"X": 0.9}, params, z=z, fp_packed=fp_packed, model=model)
    assert gated[0] == "X"


def test_model_path_without_fpnet_logits_and_empty_molecule(tmp_path):
    pool, index, query = _setup(tmp_path)
    model = _fp_model()
    ranked = channel2.predict_channel2(query, pool, index, {}, channel2.Channel2Params(), model=model)
    assert set(ranked["m1"]) == {"X", "Y"}
    query.loc[0, "adduct"] = "[M+2H]2+"
    assert channel2.predict_channel2(query, pool, index, {}, channel2.Channel2Params(), model=model)["m1"] == []


def test_diagnostics_record_the_top_raw_score_without_changing_the_order(tmp_path):
    from src import ranker

    pool, index, query = _setup(tmp_path)
    model = _fp_model()
    plain = channel2.predict_channel2(query, pool, index, {}, channel2.Channel2Params(), model=model)
    diag = {}
    traced = channel2.predict_channel2(query, pool, index, {}, channel2.Channel2Params(), model=model, diagnostics=diag)
    assert traced == plain and set(diag) == {"m1"}
    evidence = channel2.gather_evidence(query, pool, index, channel2.Channel2Params())
    arrays = channel2.candidate_arrays(evidence, pool, index, {}, channel2.Channel2Params())
    from src import ranker_features
    feats = ranker_features.candidate_features(arrays, evidence.target_mass, 1, channel2.Channel2Params())
    assert np.isclose(diag["m1"]["top_raw"], ranker.predict(model, feats).max())


def test_fp_term_z_without_mist_is_todays_fpnet_term():
    fp = np.array([3.0, 1.0, 2.0, 5.0])
    assert np.array_equal(channel2.fp_term_z(fp, None), channel2.standardize(fp))
    assert np.array_equal(channel2.fp_term_z(fp, np.full(4, np.nan)), channel2.standardize(fp))
    assert channel2.fp_term_z(None, None) is None


def test_fp_term_z_averages_views_only_where_mist_scored():
    fp = np.array([3.0, 1.0, 2.0, 5.0])
    mist = np.array([0.9, np.nan, 0.1, 0.5])
    out = channel2.fp_term_z(fp, mist)
    fp_z = channel2.standardize(fp)
    mist_z = channel2.standardize(mist[[0, 2, 3]])
    assert np.allclose(out[[0, 2, 3]], (fp_z[[0, 2, 3]] + mist_z) / 2)
    assert out[1] == fp_z[1]


def test_fp_term_z_mist_alone_when_fpnet_missing():
    mist = np.array([0.9, np.nan, 0.1])
    out = channel2.fp_term_z(None, mist)
    assert np.allclose(out[[0, 2]], channel2.standardize(mist[[0, 2]])) and out[1] == 0.0


def test_rank_evidence_mist_view(tmp_path):
    # _setup: candidates X, Y (mass 200) and analog R; FPNet z favours Y (see test_fpnet_term_reorders...)
    pool, index, query = _setup(tmp_path)
    fp_packed = np.packbits(np.array([[0, 0, 0, 0], [1, 0, 0, 0], [0, 1, 1, 1]], np.uint8), axis=1)  # R, X, Y
    z = np.array([-5.0, 5.0, 5.0, 5.0], np.float32)
    params = channel2.Channel2Params(w=1.0, v=10.0)
    evidence = channel2.gather_evidence(query, pool, index, params)
    base = channel2.rank_evidence(evidence, pool, index, {}, params, z=z, fp_packed=fp_packed)
    assert base[0] == "Y"
    # MIST returning None, or all NaN, leaves the shipped order untouched
    assert channel2.rank_evidence(evidence, pool, index, {}, params, z=z, fp_packed=fp_packed,
                                  mist_fn=lambda cand: None) == base
    assert channel2.rank_evidence(evidence, pool, index, {}, params, z=z, fp_packed=fp_packed,
                                  mist_fn=lambda cand: np.full(len(cand), np.nan)) == base
    # MIST favouring X cancels FPNet (mean z = 0 for both) -> the analog evidence (X-like) decides
    likes_x = lambda cand: np.where(pool.inchikey14[cand] == "X", 1.0, 0.0)  # noqa: E731
    assert channel2.rank_evidence(evidence, pool, index, {}, params, z=z, fp_packed=fp_packed,
                                  mist_fn=likes_x)[0] == "X"
    with pytest.raises(ValueError):
        channel2.rank_evidence(evidence, pool, index, {}, params, model=object(), mist_fn=likes_x)


def test_candidate_arrays_evidence_block(tmp_path):
    from src import evidence as evidence_mod
    pool, index, query = _setup(tmp_path)
    query = query.assign(ionization_mode="positive")
    params = channel2.Channel2Params()
    ev = channel2.gather_evidence(query, pool, index, params)
    plain = channel2.candidate_arrays(ev, pool, index, {}, params)
    assert plain.evidence is None
    arrays = channel2.candidate_arrays(ev, pool, index, {}, params, query_rows=query, with_evidence=True)
    assert set(arrays.evidence) == set(evidence_mod.EVIDENCE_FEATURES)
    assert all(len(v) == len(arrays.keys) for v in arrays.evidence.values())
    assert arrays.evidence["frag_score"].tolist() == [0.0, 0.0]  # fixture SMILES "X"/"Y" do not parse: zeros


def test_candidate_arrays_libagg_inputs(tmp_path):
    from src import channel1

    pool, index, query = _setup(tmp_path)
    params = channel2.Channel2Params()
    evidence = channel2.gather_evidence(query, pool, index, params)
    detail = channel1.LibraryDetail(2, {"Y": np.array([0.0, 0.7])}, {"Y": 0.7})
    arrays = channel2.candidate_arrays(evidence, pool, index, {"Y": 0.7}, params, lib_detail=detail, with_libagg=True)
    assert arrays.keys.tolist() == ["X", "Y"]
    assert arrays.libagg["per_spectrum"].tolist() == [[0.0, 0.0], [0.0, 0.7]]
    assert arrays.libagg["same_adduct"].tolist() == [0.0, 0.7]
    assert arrays.libagg["tan_zero_shift"].tolist() == [0.0, 0.0]  # the only analog (R) is 14 Da away


def test_candidate_arrays_libagg_without_hits_and_off_by_default(tmp_path):
    pool, index, query = _setup(tmp_path)
    params = channel2.Channel2Params()
    evidence = channel2.gather_evidence(query, pool, index, params)
    assert channel2.candidate_arrays(evidence, pool, index, {}, params).libagg is None
    arrays = channel2.candidate_arrays(evidence, pool, index, {}, params, with_libagg=True)
    assert arrays.libagg["per_spectrum"].shape == (2, 1) and not arrays.libagg["per_spectrum"].any()


def test_tan_zero_shift_uses_same_mass_analogs(tmp_path):
    pool, index, query = _setup(tmp_path)
    params = channel2.Channel2Params()
    evidence = channel2.gather_evidence(query, pool, index, params)
    index.neutral_mass[:] = evidence.target_mass  # pretend R has the target's mass
    arrays = channel2.candidate_arrays(evidence, pool, index, {}, params, with_libagg=True)
    assert arrays.libagg["tan_zero_shift"].tolist() == pytest.approx(arrays.tanimoto.max(axis=1).tolist())


class _LibaggStub:
    """Scores = -lib_mean; uses FEATURES + LIBAGG_FEATURES, no evidence block (no RDKit)."""

    best_iteration = 0

    def feature_name(self):
        from src.ranker_features import FEATURES, LIBAGG_FEATURES

        return list(FEATURES + LIBAGG_FEATURES)

    def predict(self, x, num_iteration=None):
        return -x[:, self.feature_name().index("lib_mean")]  # prefers LOW lib_mean: proves the gate is gone


def test_libagg_model_orders_without_the_gate(tmp_path):
    from src import channel1

    pool, index, query = _setup(tmp_path)
    params = channel2.Channel2Params(gate_tau=0.5)
    evidence = channel2.gather_evidence(query, pool, index, params)
    detail = channel1.LibraryDetail(1, {"X": np.array([0.9])}, {"X": 0.9})
    ranked = channel2.rank_evidence(evidence, pool, index, {"X": 0.9}, params, model=_LibaggStub(), lib_detail=detail)
    assert ranked == ["Y", "X"]  # with the gate, X (lib 0.9 >= 0.5) would be first


class _Ev2Stub(_LibaggStub):
    """Gate-free stub that also reads the EV2 block: scores = analog_np."""

    def feature_name(self):
        from src.ranker_features import EV2_FEATURES

        return super().feature_name() + list(EV2_FEATURES)

    def predict(self, x, num_iteration=None):
        return x[:, self.feature_name().index("analog_np")]


def test_ranker_with_ev2_features_gets_the_ev2_block(tmp_path, monkeypatch):
    from src import channel1, evidence2
    from src.ranker_features import EV2_FEATURES

    def fake_ev2(smiles, *args):  # RDKit-free stand-in; X is the only "NP-analog" candidate
        out = {name: np.zeros(len(smiles)) for name in EV2_FEATURES if name not in ("analog_x_fz", "frag_x_fz")}
        out["analog_np"] = np.array([1.0 if s == "X" else 0.0 for s in smiles])
        return out

    monkeypatch.setattr(evidence2, "ev2_columns", fake_ev2)
    pool, index, query = _setup(tmp_path)
    params = channel2.Channel2Params()
    evidence = channel2.gather_evidence(query, pool, index, params)
    detail = channel1.LibraryDetail(1, {"X": np.array([0.9])}, {"X": 0.9})
    ranked = channel2.rank_evidence(evidence, pool, index, {"X": 0.9}, params, model=_Ev2Stub(), lib_detail=detail,
                                    query_rows=query.assign(ionization_mode="positive"))
    assert ranked == ["X", "Y"]  # the libagg-only stub orders Y first; here analog_np decides


def test_model_without_libagg_keeps_the_gate(tmp_path):
    pool, index, query = _setup(tmp_path)
    params = channel2.Channel2Params(gate_tau=0.5)
    evidence = channel2.gather_evidence(query, pool, index, params)
    ranked = channel2.rank_evidence(evidence, pool, index, {"Y": 0.9}, params, model=_fp_model())
    assert ranked[0] == "Y"


def test_ranker_u_adds_the_isdb_z_score_to_the_gate_free_ranker(tmp_path):
    from src import channel1

    pool, index, query = _setup(tmp_path)
    evidence = channel2.gather_evidence(query, pool, index, channel2.Channel2Params())
    detail = channel1.LibraryDetail(1, {"X": np.array([0.9])}, {"X": 0.9})
    sims = lambda keys: np.array([{"X": 0.9, "Y": 0.1}[k] for k in keys])  # noqa: E731  ISDB prefers X
    rank = lambda params, fn=None: channel2.rank_evidence(  # noqa: E731
        evidence, pool, index, {"X": 0.9}, params, model=_LibaggStub(), lib_detail=detail, isdb_sims_fn=fn)
    assert rank(channel2.Channel2Params()) == ["Y", "X"]                       # the stub alone
    assert rank(channel2.Channel2Params(), sims) == ["Y", "X"]                 # ranker_u = 0: library ignored
    assert rank(channel2.Channel2Params(ranker_u=0.5), sims) == ["Y", "X"]     # z(ranker) 1 vs -1; 0.5 * z(ISDB) -0.5 vs 0.5
    assert rank(channel2.Channel2Params(ranker_u=2.0), sims) == ["X", "Y"]
    with pytest.raises(ValueError):
        rank(channel2.Channel2Params(ranker_u=0.5))                            # no library: never a silent fall-back
    with pytest.raises(ValueError):                                            # gated ranker: not wired
        channel2.rank_evidence(evidence, pool, index, {"Y": 0.9}, channel2.Channel2Params(ranker_u=0.5),
                               model=_fp_model(), isdb_sims_fn=sims)


class _IsdbStub(_LibaggStub):
    """Scores = isdb_score: a ranker trained with the ISDB block."""

    def feature_name(self):
        from src.ranker_features import ISDB_FEATURES

        return super().feature_name() + list(ISDB_FEATURES)

    def predict(self, x, num_iteration=None):
        return x[:, self.feature_name().index("isdb_score")]


def test_ranker_with_isdb_features_needs_and_uses_the_library(tmp_path):
    from src import channel1

    pool, index, query = _setup(tmp_path)
    params = channel2.Channel2Params()
    evidence = channel2.gather_evidence(query, pool, index, params)
    detail = channel1.LibraryDetail(1, {"X": np.array([0.9])}, {"X": 0.9})
    sims = lambda keys: np.array([{"X": 0.9, "Y": 0.1}[k] for k in keys])  # noqa: E731
    kwargs = dict(model=_IsdbStub(), lib_detail=detail)
    assert channel2.rank_evidence(evidence, pool, index, {"X": 0.9}, params, isdb_sims_fn=sims, **kwargs) == ["X", "Y"]
    with pytest.raises(ValueError):
        channel2.rank_evidence(evidence, pool, index, {"X": 0.9}, params, **kwargs)


def test_ranker_pop_adds_the_popularity_term_to_the_gate_free_ranker(tmp_path):
    from src import channel1

    pool, index, query = _setup(tmp_path)
    evidence = channel2.gather_evidence(query, pool, index, channel2.Channel2Params())
    detail = channel1.LibraryDetail(1, {"X": np.array([0.9])}, {"X": 0.9})
    pop = {"X": 3.0}  # Y not in PubChem -> 0
    rank = lambda params, popularity=pop: channel2.rank_evidence(  # noqa: E731
        evidence, pool, index, {"X": 0.9}, params, model=_LibaggStub(), lib_detail=detail, popularity=popularity)
    assert rank(channel2.Channel2Params()) == ["Y", "X"]                    # ranker_pop = 0: popularity ignored
    assert rank(channel2.Channel2Params(ranker_pop=0.5)) == ["Y", "X"]      # z 1 vs -1 + 0.5 * 3 -> 1 vs 0.5
    assert rank(channel2.Channel2Params(ranker_pop=1.0)) == ["X", "Y"]      # -1 + 3 = 2 > 1
    with pytest.raises(ValueError):
        rank(channel2.Channel2Params(ranker_pop=0.5), None)                 # no table: never a silent fall-back
    with pytest.raises(ValueError):                                         # gated ranker: not wired
        channel2.rank_evidence(evidence, pool, index, {"Y": 0.9}, channel2.Channel2Params(ranker_pop=0.5),
                               model=_fp_model(), popularity=pop)


def test_predict_channel2_propagation_off_by_weight_keeps_v43_and_keeps_every_candidate(tmp_path):
    from src import channel1
    from src import propagation as tp

    pool, index, query = _setup(tmp_path)
    second = query.copy()
    second["molecule_id"] = "B"
    second.index = second.index + 1000
    q = pd.concat([query.assign(molecule_id="A"), second])
    details = {m: channel1.LibraryDetail(1, {"X": np.array([0.9])}, {"X": 0.9}) for m in q["molecule_id"].unique()}
    preds = {m: [("X", 0.9)] for m in q["molecule_id"].unique()}
    params = channel2.Channel2Params()
    base = channel2.predict_channel2(q, pool, index, preds, params, model=_LibaggStub(), lib_details=details)
    logs = []
    zero = channel2.predict_channel2(q, pool, index, preds, params, model=_LibaggStub(), lib_details=details,
                                     propagation=tp.PropagationParams(u=0.0), log=logs.append)
    four = channel2.predict_channel2(q, pool, index, preds, params, model=_LibaggStub(), lib_details=details,
                                     propagation=tp.PropagationParams(form="N", u=4.0), log=logs.append)
    assert base == zero
    assert all(sorted(base[m]) == sorted(four[m]) for m in base)
    assert logs and "test propagation" in logs[0]
    with pytest.raises(ValueError):
        channel2.predict_channel2(q, pool, index, preds, params, model=_fp_model(), propagation=tp.PropagationParams())
