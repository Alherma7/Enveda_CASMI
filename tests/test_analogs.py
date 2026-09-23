import numpy as np
import pandas as pd

from src import analogs, config, similarity
from src import pool as pool_mod

PROTON = config.ADDUCTS["[M+H]+"][2]


def _fp(bit):
    dense = np.zeros(2048, dtype=np.uint8)
    dense[bit] = 1
    return np.packbits(dense)


def _pool(tmp_path, keys, masses):
    frame = pd.DataFrame({"inchikey14": keys, "smiles": keys, "neutral_mass": masses, "source": ["coconut"] * len(keys)})
    pool_mod.save_pool(frame, np.stack([_fp(i) for i in range(len(keys))]), tmp_path)
    return pool_mod.load_pool(tmp_path)


def test_representative_rows_picks_richest_valid_row_per_structure():
    meta = pd.DataFrame(
        {
            "inchikey14": ["A", "A", "A", "B"],
            "adduct": ["[M+H]+", "[M+H]+", "[2M+H]+", "[M-H]-"],
            "precursor_mz": [101.0, 101.0, 201.0, 99.0],
            "num_peaks": [5, 9, 50, 3],
        }
    )
    assert analogs.representative_rows(meta).tolist() == [1, 3]


def test_build_analog_index_sorts_by_mass_and_drops_keys_missing_from_pool(tmp_path):
    pool = _pool(tmp_path, ["A", "B"], [100.0, 150.0])
    rep_df = pd.DataFrame(
        {
            "inchikey14": ["B", "A", "Z"],
            "precursor_mz": [150.0 + PROTON, 100.0 + PROTON, 120.0 + PROTON],
            "adduct": ["[M+H]+"] * 3,
            "ms2_mzs": [np.array([60.0, 80.0])] * 3,
            "ms2_normalized_intensities": [np.array([1.0, 0.5])] * 3,
        }
    )
    index = analogs.build_analog_index(rep_df, pool)
    assert index.inchikey14.tolist() == ["A", "B"]
    assert np.allclose(index.neutral_mass, [100.0, 150.0])
    assert np.array_equal(index.fingerprints[1], pool.fingerprints[pool.row_of["B"]])


def test_molecule_analogs_finds_shifted_analog_and_respects_window(tmp_path):
    pool = _pool(tmp_path, ["A", "B", "C"], [100.0, 114.0, 400.0])
    rep_df = pd.DataFrame(
        {
            "inchikey14": ["A", "B", "C"],
            "precursor_mz": [100.0 + PROTON, 114.0 + PROTON, 400.0 + PROTON],
            "adduct": ["[M+H]+"] * 3,
            "ms2_mzs": [np.array([50.0, 70.0]), np.array([64.0, 84.0]), np.array([50.0, 70.0])],
            "ms2_normalized_intensities": [np.array([1.0, 0.5])] * 3,
        }
    )
    index = analogs.build_analog_index(rep_df, pool)
    # the query must be cleaned exactly like the references (entropy weighting changes probs)
    query = [similarity.clean_spectrum(np.array([64.0, 84.0]), np.array([1.0, 0.5]))]
    rows, sims = analogs.molecule_analogs(index, query, target_mass=114.0, window_da=200.0, n_analog=10)
    keys = index.inchikey14[rows].tolist()
    assert keys[0] in {"A", "B"} and set(keys[:2]) == {"A", "B"}  # B exact, A after +14 shift
    assert np.allclose(sims[:2], 1.0)
    assert "C" not in keys  # 286 Da away, outside the window


def test_molecule_analogs_empty_inputs(tmp_path):
    pool = _pool(tmp_path, ["A"], [100.0])
    rep_df = pd.DataFrame(
        {
            "inchikey14": ["A"],
            "precursor_mz": [100.0 + PROTON],
            "adduct": ["[M+H]+"],
            "ms2_mzs": [np.array([50.0])],
            "ms2_normalized_intensities": [np.array([1.0])],
        }
    )
    index = analogs.build_analog_index(rep_df, pool)
    rows, sims = analogs.molecule_analogs(index, [], target_mass=100.0)
    assert len(rows) == 0 and len(sims) == 0
    rows, sims = analogs.molecule_analogs(index, [(np.array([50.0]), np.array([1.0]))], target_mass=900.0)
    assert len(rows) == 0
