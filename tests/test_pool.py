import numpy as np
import pandas as pd

from src import pool as pool_mod


def _fp(bits):
    dense = np.zeros(2048, dtype=np.uint8)
    dense[list(bits)] = 1
    return np.packbits(dense)


def _make_pool(tmp_path):
    frame = pd.DataFrame(
        {
            "inchikey14": ["C", "A", "B"],
            "smiles": ["CCC", "C", "CC"],
            "neutral_mass": [300.0, 100.0, 100.0005],
            "source": ["train", "coconut", "coconut"],
        }
    )
    fps = np.stack([_fp({5}), _fp({1, 2}), _fp({1, 3})])
    pool_mod.save_pool(frame, fps, tmp_path)
    return pool_mod.load_pool(tmp_path)


def test_save_and_load_sorts_by_mass_and_keeps_rows_aligned(tmp_path):
    pool = _make_pool(tmp_path)
    assert pool.inchikey14.tolist() == ["A", "B", "C"]
    assert pool.row_of == {"A": 0, "B": 1, "C": 2}
    assert np.array_equal(pool.fingerprints[2], _fp({5}))
    assert pool.source[2] == "train"


def test_window_is_ppm_based_and_honours_exclude(tmp_path):
    pool = _make_pool(tmp_path)
    assert pool_mod.window(pool, 100.0, 8.5).tolist() == [0, 1]
    assert pool_mod.window(pool, 100.0, 1.0).tolist() == [0]
    assert pool_mod.window(pool, 100.0, 8.5, exclude=frozenset({"A"})).tolist() == [1]
    assert len(pool_mod.window(pool, 200.0, 8.5)) == 0


def test_tanimoto_known_values_and_empty_inputs():
    a = np.stack([_fp({1, 2}), _fp({7})])
    b = np.stack([_fp({1, 3}), _fp({1, 2})])
    sim = pool_mod.tanimoto(a, b)
    assert np.allclose(sim, [[1 / 3, 1.0], [0.0, 0.0]])
    assert pool_mod.tanimoto(a, np.empty((0, 256), np.uint8)).shape == (2, 0)
    zero = np.zeros((1, 256), np.uint8)
    assert pool_mod.tanimoto(zero, zero)[0, 0] == 0.0


def test_fp_dot_matches_dense_product():
    rng = np.random.default_rng(0)
    dense = rng.integers(0, 2, size=(4, 13)).astype(np.uint8)
    z = rng.normal(size=13).astype(np.float32)
    packed = np.packbits(dense, axis=1)
    assert np.allclose(pool_mod.fp_dot(packed, z), dense.astype(np.float32) @ z, atol=1e-5)
    assert pool_mod.fp_dot(packed[:0], z).shape == (0,)
