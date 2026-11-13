import numpy as np
import pandas as pd
import pytest

from src import channel2, class2eval, ranker_data, ranker_features
from src import pool as pool_mod
from src.channel2 import CandidateArrays


def test_query_libs_per_cohort():
    assert ranker_data.QUERY_LIBS == {
        "tuning": class2eval.TUNING_LIBS,
        "internal_val_np": class2eval.TUNING_LIBS,
        "report_b": class2eval.REPORT_B_LIBS,
        "report_a": (class2eval.REPORT_LIB,),
        "class1_tims": ("enveda-180",),
        "e180": ("enveda-180",),
        "pcl_benefit": class2eval.TUNING_LIBS,
    }


def test_internal_val_np_keeps_coconut_structures_with_a_natural_product_spectrum(tmp_path):
    frame = pd.DataFrame({"inchikey14": ["A", "B", "C", "D"], "smiles": ["A", "B", "C", "D"],
                          "neutral_mass": [1.0, 2.0, 3.0, 4.0], "source": ["coconut", "coconut", "train", "coconut"]})
    pool_mod.save_pool(frame, np.zeros((4, pool_mod.FP_BYTES), np.uint8), tmp_path)
    pool = pool_mod.load_pool(tmp_path)
    meta = pd.DataFrame({"inchikey14": ["A", "A", "B", "C", "D", "E"],
                         "ingest_lib": ["enveda-180", "riken", "enveda-180", "riken", "gnps", "riken"]})
    # A: coconut + riken -> in; B: only enveda-180 -> out; C: train-only pool source -> out;
    # D: coconut + gnps -> in; E: not in internal_val -> out
    assert ranker_data.internal_val_np(meta, ["A", "B", "C", "D"], pool) == ["A", "D"]


def test_pcl_benefit_keys_need_np_spectrum_outside_coconut_and_inside_pubchemlite(tmp_path):
    frame = pd.DataFrame({"inchikey14": ["A", "B", "C", "D", "F"], "smiles": ["A", "B", "C", "D", "F"],
                          "neutral_mass": [1.0, 2.0, 3.0, 4.0, 5.0],
                          "source": ["train", "coconut", "train", "train", "train"]})
    pool_mod.save_pool(frame, np.zeros((5, pool_mod.FP_BYTES), np.uint8), tmp_path)
    pool = pool_mod.load_pool(tmp_path)
    meta = pd.DataFrame({"inchikey14": ["A", "B", "C", "D", "E", "F"],
                         "ingest_lib": ["riken", "riken", "enveda-180", "gnps", "riken", "massbank"]})
    # A: train + riken + PubChemLite -> in; B: COCONUT -> out; C: only enveda-180 -> out; D: not in PubChemLite -> out;
    # E: not in internal_val -> out; F: train + massbank + PubChemLite -> in
    pcl = {"A", "B", "C", "E", "F"}
    assert ranker_data.pcl_benefit_keys(meta, ["A", "B", "C", "D", "F"], pool, pcl) == ["A", "F"]


def test_mass_chunks_sorted_and_sized():
    masses = {"a": 300.0, "b": 100.0, "c": 200.0, "d": np.nan, "e": 150.0}
    assert ranker_data.mass_chunks(masses, 2) == [["b", "e"], ["c", "a"], ["d"]]


def test_molecule_frame():
    arrays = CandidateArrays(np.array(["A", "B"], dtype=object), np.array([0.9, 0.0]), np.zeros((2, 0)),
                             np.zeros(0), None, np.array([0.001, 0.0]))
    params = channel2.Channel2Params(gate_tau=0.8)
    assert ranker_data.molecule_frame(arrays, "Z", 300.0, 2, params) is None
    out = ranker_data.molecule_frame(arrays, "B", 300.0, 2, params)
    assert out["label"].tolist() == [0, 1] and out["gated"].tolist() == [True, False]
    assert out["mass_error_da"].tolist() == [0.001, 0.0]
    assert out["candidate"].tolist() == ["A", "B"]
    assert list(out.columns[:16]) == list(ranker_features.FEATURES)


def test_combine_parts_renumbers_groups_globally_and_keeps_rows_contiguous():
    def part(n_groups, with_truth):
        groups = pd.DataFrame({"group": range(n_groups), "molecule": [f"x{i}" for i in range(n_groups)],
                               "truth_in_candidates": with_truth})
        rows = [g for g, ok in zip(range(n_groups), with_truth) if ok for _ in range(2)]
        return pd.DataFrame({"group": rows, "label": [1, 0] * (len(rows) // 2)}), groups

    frame, groups = ranker_data.combine_parts([part(2, [True, True]), part(3, [True, False, True])])
    assert groups["group"].tolist() == [0, 1, 2, 3, 4]
    assert frame["group"].tolist() == [0, 0, 1, 1, 2, 2, 4, 4]
    assert ranker_data.combine_parts([]) == (None, None)


def test_class1_assignment_picks_the_richest_query_library_and_needs_another_library():
    meta = pd.DataFrame({
        "inchikey14": ["A", "A", "A", "A", "B", "B", "C", "D", "D"],
        "ingest_lib": ["riken", "riken", "mona", "enveda-180", "gnps", "gnps", "riken", "mona", "riken"],
    })
    # A: riken (2 rows) is its richest query lib, mona + enveda-180 stay as references;
    # B and C: every spectrum in one library -> no Class-1 reference -> left out;
    # D: tie between mona and riken (1 row each) -> alphabetical, "mona"
    got = ranker_data.class1_assignment(meta, ["A", "B", "C", "D"], ("riken", "mona", "gnps"))
    assert got == {"A": "riken", "D": "mona"}


def test_class1_assignment_report_a_style_single_query_library():
    meta = pd.DataFrame({"inchikey14": ["A", "A", "B"], "ingest_lib": ["enveda-np-examples", "gnps", "enveda-np-examples"]})
    assert ranker_data.class1_assignment(meta, ["A", "B"], ("enveda-np-examples",)) == {"A": "enveda-np-examples"}


def test_e180_only_keeps_held_out_structures_seen_in_enveda180_alone_and_samples_reproducibly():
    meta = pd.DataFrame({"inchikey14": ["A", "A", "B", "B", "C", "D", "E", "F"],
                         "ingest_lib": ["enveda-180", "enveda-180", "enveda-180", "gnps", "gnps", "enveda-180",
                                        "enveda-180", "enveda-180"]})
    held_out = ["A", "B", "C", "D", "E"]  # F is not held out; B also has a public spectrum; C has no enveda-180 one
    assert ranker_data.e180_only(meta, held_out) == ["A", "D", "E"]
    two = ranker_data.e180_only(meta, held_out, size=2, seed=1)
    assert len(two) == 2 and set(two) <= {"A", "D", "E"} and two == ranker_data.e180_only(meta, held_out, size=2, seed=1)


def test_class1_tims_keys_need_an_enveda180_spectrum_and_another_instrument():
    rows = pd.DataFrame({
        "inchikey14": ["A", "A", "B", "C", "C", "D"],
        "ingest_lib": ["enveda-180", "gnps", "enveda-180", "enveda-180", "enveda-np-examples", "gnps"],
        "instrument_type": ["timsTOF", "Orbitrap", "timsTOF", "timsTOF", "timsTOF", "qTof"],
    })
    assert ranker_data.class1_tims_keys(rows) == ["A"]  # B: no other instrument; C: other row is timsTOF; D: no enveda-180


def test_query_libs_has_class1_tims():
    assert ranker_data.QUERY_LIBS["class1_tims"] == ("enveda-180",)


def test_add_isdb_features_matches_the_per_molecule_block():
    from src import library_features

    frame = pd.DataFrame({"group": [0, 0, 0, 1, 1], "isdb_sim": [0.2, np.nan, 0.6, np.nan, 0.3]})
    out = ranker_data.add_isdb_features(frame)
    for start, stop in ((0, 3), (3, 5)):
        block = library_features.isdb_columns(frame["isdb_sim"].to_numpy()[start:stop])
        for name in ranker_features.ISDB_FEATURES:
            assert np.allclose(out[name].to_numpy()[start:stop], block[name])


def test_candidate_features_append_the_isdb_block_last():
    arrays = CandidateArrays(np.array(["A", "B"], dtype=object), np.array([0.9, 0.0]), np.zeros((2, 0)),
                             np.zeros(0), None, np.array([0.001, 0.0]), isdb=np.array([np.nan, 0.5]))
    out = ranker_features.candidate_features(arrays, 300.0, 2, channel2.Channel2Params())
    assert list(out.columns) == list(ranker_features.FEATURES + ranker_features.ISDB_FEATURES)
    assert out["isdb_covered"].tolist() == [0.0, 1.0]


def test_augmented_pool_keeps_mass_order_and_fingerprints_aligned():
    pool = pool_mod.CandidatePool(inchikey14=np.array(["A", "C"], dtype=object), smiles=np.array(["a", "c"], dtype=object),
                                  neutral_mass=np.array([100.0, 300.0]), source=np.array(["coconut", "train"], dtype=object),
                                  fingerprints=np.array([[1] * 256, [3] * 256], dtype=np.uint8))
    fp_packed = np.array([[10, 10], [30, 30]], dtype=np.uint8)
    extra = pd.DataFrame({"inchikey14": ["B"], "smiles": ["b"], "neutral_mass": [200.0], "source": ["pubchem"]})
    joined, fp = ranker_data.augmented_pool(pool, fp_packed, extra, np.full((1, 256), 2, np.uint8), np.array([[20, 20]], np.uint8))
    assert joined.inchikey14.tolist() == ["A", "B", "C"] and joined.row_of["B"] == 1
    assert joined.neutral_mass.tolist() == [100.0, 200.0, 300.0] and joined.source.tolist() == ["coconut", "pubchem", "train"]
    assert joined.fingerprints[:, 0].tolist() == [1, 2, 3] and fp[:, 0].tolist() == [10, 20, 30]
    with pytest.raises(ValueError):
        ranker_data.augmented_pool(joined, fp, extra, np.full((1, 256), 2, np.uint8), np.array([[20, 20]], np.uint8))


def test_extra_exclusions_leave_each_group_only_its_own_extras():
    selection = pd.DataFrame({"molecule": ["M", "M", "M", "N"], "draw": [0, 0, 1, 0], "inchikey14": ["X", "Y", "Y", "Z"]})
    out = ranker_data.extra_exclusions(selection, ["X", "Y", "Z"])
    assert out[("M", 0)] == {"Z"} and out[("M", 1)] == {"X", "Z"} and out[("N", 0)] == {"X", "Y"}


def test_instrument_family_groups_raw_instrument_names():
    raw = pd.Series(["timsTOF", "Orbitrap", "LC-ESI-QFT", "ESI-QTOF", "LC-ESI-ITFT", "LC-ESI-QQ", "Linear Ion Trap",
                     None, "Maxis II HD Q-TOF Bruker", "weird"])
    assert ranker_data.instrument_family(raw).tolist() == [
        "tims", "orbitrap", "orbitrap", "qtof", "orbitrap", "qqq", "iontrap", "unknown", "qtof", "unknown"]


def test_class1x_hides_same_family_references_and_drops_molecules_left_without_one():
    meta = pd.DataFrame({
        "inchikey14": ["A", "A", "A", "A", "B", "B", "C", "C", "D"],
        "ingest_lib": ["riken", "riken", "mona", "gnps", "riken", "mona", "riken", "mona", "mona"],
        "instrument_type": ["Orbitrap", "QTOF", "Orbitrap", "QTOF", "Orbitrap", "Orbitrap", "QTOF", None, "Orbitrap"],
    })
    assignment = {"A": "riken", "B": "riken", "C": "riken"}
    kept, hidden = ranker_data.class1x_assignment(meta, assignment)
    # A queries Orbitrap + QTOF from riken: its mona Orbitrap and gnps QTOF rows are hidden too -> nothing left -> out;
    # B: its only other row is Orbitrap like the query -> out; C: other row has an unknown instrument -> kept;
    # dropped molecules are no longer queries, so their spectra stay ordinary references (as in class1); D: not held
    assert kept == {"C": "riken"}
    assert hidden.tolist() == [False, False, False, False, False, False, True, False, False]
