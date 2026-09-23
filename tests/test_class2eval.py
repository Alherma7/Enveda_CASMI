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
