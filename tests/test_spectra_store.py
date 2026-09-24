import time

import numpy as np
import pandas as pd

from src import spectra_store as ss


def test_prep_peaks_cuts_above_precursor_floors_and_caps():
    mz = np.array([50.0, 60.0, 99.0, 102.0, 300.0])
    it = np.array([1.0, 0.0001, 0.5, 0.2, 0.9])
    out_mz, out_it = ss.prep_peaks(mz, it, 100.0)
    assert out_mz.tolist() == [50.0, 99.0]  # 60 below the 1e-3 floor; 102 and 300 above precursor + 1.5
    assert np.allclose(out_it, np.sqrt([1.0, 0.5]))
    many = np.linspace(10, 900, 3000)
    out_mz, _ = ss.prep_peaks(many, np.linspace(1.0, 0.01, 3000), 1000.0)
    assert len(out_mz) == ss.MAX_PEAKS and np.all(np.diff(out_mz) > 0)
    assert ss.prep_peaks(np.array([200.0]), np.array([1.0]), 100.0)[0].size == 0
    assert ss.prep_peaks(np.array([]), np.array([]), 100.0)[0].size == 0


def test_prep_peaks_stays_fast_on_noisy_spectra():
    rng = np.random.default_rng(0)
    mz, it = np.sort(rng.uniform(50, 1000, 5000)), rng.uniform(0.01, 1, 5000)
    start = time.time()
    for _ in range(20):
        ss.prep_peaks(mz, it, 1000.0)
    assert time.time() - start < 1.0


def test_defaults_for_unknown_or_missing_fields():
    assert ss.ADDUCT_LIST[ss.ADDUCT_IX.get("[M+Weird]+", ss.ADDUCT_IX["<unk>"])] == "<unk>"
    assert ss.instr_family(None) == 4 and ss.instr_family("timsTOF Pro") == 0
    assert ss.collision_energy(None) == 25.0
    assert ss.collision_energy(np.array([])) == 25.0
    assert ss.collision_energy(np.array([np.nan, 20.0, 40.0])) == 30.0
    assert ss.collision_energy([np.nan]) == 25.0
    assert ss.polarity("negative", "[M+H]+") == -1.0
    assert ss.polarity(None, "[M-H]-") == -1.0 and ss.polarity(None, "[M+H]+") == 1.0


def test_encode_rows_without_optional_columns():
    df = pd.DataFrame(
        {
            "precursor_mz": [101.0, 201.0],
            "adduct": ["[M+H]+", "[M+Weird]+"],
            "ms2_mzs": [[50.0, 60.0], [300.0]],  # second: only peak above precursor
            "ms2_normalized_intensities": [[1.0, 0.5], [1.0]],
        }
    )
    enc = ss.encode_rows(df)
    assert len(enc) == 2 and enc.n_peaks.tolist() == [2, 0]
    assert enc.mz.shape == (2, ss.MAX_PEAKS) and enc.mz[0, :2].tolist() == [50.0, 60.0]
    assert enc.adduct[1] == ss.ADDUCT_IX["<unk>"] and enc.collision_energy.tolist() == [25.0, 25.0]
    assert enc.polarity.tolist() == [1.0, 1.0] and enc.instrument.tolist() == [4, 4]


def test_build_and_open_store_round_trip(tmp_path):
    df = pd.DataFrame(
        {
            "inchikey14": ["A", "B", "C"],
            "ingest_lib": ["riken", "gnps", "mona"],
            "precursor_mz": [101.0, 201.0, 151.0],
            "adduct": ["[M+H]+"] * 3,
            "instrument_type": ["timsTOF", "Orbitrap", None],
            "ionization_mode": ["positive", "positive", "negative"],
            "collision_energy_ev": [[20.0], None, [10.0, 30.0]],
            "ms2_mzs": [[50.0], [60.0, 70.0], [80.0]],
            "ms2_normalized_intensities": [[1.0], [1.0, 0.25], [1.0]],
        }
    )
    df.to_parquet(tmp_path / "train.parquet", row_group_size=2)
    assert ss.build_store(tmp_path / "train.parquet", tmp_path / "store", log=lambda _m: None) == 3
    enc, rows = ss.open_store(tmp_path / "store")
    assert rows["inchikey14"].tolist() == ["A", "B", "C"] and rows["ingest_lib"].tolist() == ["riken", "gnps", "mona"]
    assert enc.n_peaks.tolist() == [1, 2, 1] and enc.instrument.tolist() == [0, 1, 4]
    assert enc.collision_energy.tolist() == [20.0, 25.0, 20.0] and enc.polarity.tolist() == [1.0, 1.0, -1.0]
    assert np.allclose(enc.intensity[1, :2].astype(np.float32), [1.0, 0.5])
