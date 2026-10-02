import numpy as np
import pandas as pd
import pytest

from src import pool as pool_mod
from src import pubchemlite
from src.channel2 import MoleculeEvidence


def _fp(bits):
    dense = np.zeros(2048, dtype=np.uint8)
    dense[list(bits)] = 1
    return np.packbits(dense)


def _base_pool(tmp_path):
    frame = pd.DataFrame({"inchikey14": ["A", "B", "C"], "smiles": ["C", "CC", "CCC"],
                          "neutral_mass": [100.0, 100.0005, 300.0], "source": ["coconut", "coconut", "train"]})
    pool_mod.save_pool(frame, np.stack([_fp({1}), _fp({2}), _fp({3})]), tmp_path)
    return pool_mod.load_pool(tmp_path)


def _extra():
    return pd.DataFrame({"inchikey14": ["X", "Y"], "smiles": ["N", "NN"], "neutral_mass": [100.0003, 299.9999],
                         "source": ["pubchemlite", "pubchemlite"]})


def test_read_pubchemlite_renames_and_drops_incomplete_rows(tmp_path):
    path = tmp_path / "pcl.csv"
    pd.DataFrame({"Identifier": [1, 2, 3], "FirstBlock": ["K1", "K2", None], "SMILES": ["C", None, "N"],
                  "MonoisotopicMass": [16.03, 30.05, 17.03], "CompoundName": ["a", "b", "c"]}).to_csv(path, index=False)
    frame = pubchemlite.read_pubchemlite(path)
    assert frame.columns.tolist() == ["inchikey14", "smiles", "mass"]
    assert frame["inchikey14"].tolist() == ["K1"]


def test_near_any_uses_ppm_of_the_target_and_both_neighbours():
    targets = [100.0, 200.0]
    masses = [100.0008, 100.0009, 199.9983, 150.0, 50.0, 250.0]
    # 8.5 ppm of 100 = 0.00085 Da; of 200 = 0.0017 Da
    assert pubchemlite.near_any(masses, targets, 8.5).tolist() == [True, False, True, False, False, False]
    assert not pubchemlite.near_any([1.0], [], 8.5).any()


def test_append_rows_keeps_base_indices_and_extends_every_array(tmp_path):
    pool = _base_pool(tmp_path)
    ext = pubchemlite.append_rows(pool, _extra(), np.stack([_fp({7}), _fp({8})]))
    assert ext.inchikey14.tolist() == ["A", "B", "C", "X", "Y"]
    assert ext.row_of["X"] == 3 and ext.row_of["A"] == 0
    assert np.array_equal(ext.fingerprints[4], _fp({8}))
    assert ext.source[3] == "pubchemlite"


def test_append_rows_rejects_unsorted_tail_and_repeated_keys(tmp_path):
    pool = _base_pool(tmp_path)
    fps = np.stack([_fp({7}), _fp({8})])
    with pytest.raises(ValueError):
        pubchemlite.append_rows(pool, _extra().iloc[::-1], fps)
    repeated = _extra().assign(inchikey14=["A", "Y"])
    with pytest.raises(ValueError):
        pubchemlite.append_rows(pool, repeated, fps)


def test_tail_window_and_extend_evidence_add_only_tail_rows_in_the_window(tmp_path):
    pool = _base_pool(tmp_path)
    ext = pubchemlite.append_rows(pool, _extra(), np.stack([_fp({7}), _fp({8})]))
    assert pubchemlite.tail_window(ext, 3, 100.0, 8.5).tolist() == [3]
    assert pubchemlite.tail_window(ext, 3, 300.0, 8.5).tolist() == [4]
    assert pubchemlite.tail_window(ext, 3, 200.0, 8.5).tolist() == []
    ev = MoleculeEvidence(100.0, pool_mod.window(pool, 100.0, 8.5), np.array([0]), np.array([0.5]))
    out = pubchemlite.extend_evidence(ev, ext, 3, 8.5)
    assert out.candidates.tolist() == [0, 1, 3]
    assert out.analog_rows is ev.analog_rows and out.target_mass == 100.0
    empty = MoleculeEvidence(np.nan, np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0))
    assert pubchemlite.extend_evidence(empty, ext, 3, 8.5) is empty


def test_net_per_molecule_matches_the_preregistered_formula():
    net = pubchemlite.net_per_molecule([-0.1, 0.0], [0.0, -0.2], s2=0.1, t2=0.05, rr_recovered=0.4, p_class1=0.2)
    expected = [0.8 * (0.85 * -0.1 + 0.04) + 0.0, 0.8 * 0.04 + 0.2 * -0.2]
    assert np.allclose(net, expected)
