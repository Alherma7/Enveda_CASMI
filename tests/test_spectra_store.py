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


def test_merge_peaks_of_two_identical_spectra_is_that_spectrum_normalised():
    mz = np.array([50.0, 80.0, 120.0])
    it = np.array([2.0, 4.0, 1.0])
    got_mz, got_it = ss.merge_peaks([(mz, it), (mz, it)])
    assert np.allclose(got_mz, mz) and np.allclose(got_it, it / 4.0)


def test_merge_peaks_fuses_close_mz_keeping_the_stronger_peak():
    got_mz, got_it = ss.merge_peaks([(np.array([50.0, 80.0]), np.array([1.0, 0.5])),
                                     (np.array([50.003, 90.0]), np.array([0.2, 1.0]))])
    assert np.allclose(got_mz, [50.0, 80.0, 90.0]) and np.allclose(got_it, [1.0, 0.5, 1.0])


def _molecule_frame():
    return pd.DataFrame({
        "molecule_id": ["m1", "m1", "m2", "m3"],
        "precursor_mz": [201.0, 203.0, 150.0, 100.0],
        "adduct": ["[M+H]+", "[M+Na]+", "[M+H]+", "[M+H]+"],
        "ms2_mzs": [[50.0, 80.0], [60.0], [40.0, 70.0], [300.0]],
        "ms2_normalized_intensities": [[1.0, 0.5], [1.0], [1.0, 0.3], [1.0]],
    })


def test_encode_merged_one_row_per_molecule_with_public_metadata():
    enc, ids = ss.encode_merged(_molecule_frame())
    assert ids.tolist() == ["m1", "m2", "m3"]
    assert enc.n_peaks.tolist() == [3, 2, 0]                     # m3: every peak above precursor + 1.5
    assert enc.precursor_mz[0] == 202.0                          # median precursor
    assert enc.adduct[0] == ss.ADDUCT_IX["[M+H]+"]               # first row's adduct
    assert enc.collision_energy[0] == 25.0


def test_encode_merged_of_one_spectrum_equals_prep_peaks():
    frame = _molecule_frame().iloc[[2]]
    enc, _ids = ss.encode_merged(frame)
    mz, it = ss.prep_peaks([40.0, 70.0], [1.0, 0.3], 150.0)
    assert np.allclose(enc.mz[0, :2], mz) and np.allclose(enc.intensity[0, :2].astype(np.float32), it, atol=1e-3)


def test_build_store_appends_several_files_in_order(tmp_path):
    def frame(keys, lib):
        return pd.DataFrame({"inchikey14": keys, "ingest_lib": [lib] * len(keys), "precursor_mz": [101.0] * len(keys),
                             "adduct": ["[M+H]+"] * len(keys), "instrument_type": ["timsTOF"] * len(keys),
                             "ionization_mode": ["positive"] * len(keys), "collision_energy_ev": [None] * len(keys),
                             "ms2_mzs": [[50.0, 60.0]] * len(keys), "ms2_normalized_intensities": [[1.0, 0.5]] * len(keys)})
    frame(["A", "B", "C"], "riken").to_parquet(tmp_path / "a.parquet", row_group_size=2)
    frame(["X", "Y"], "isdb").to_parquet(tmp_path / "b.parquet")
    n = ss.build_store([tmp_path / "a.parquet", tmp_path / "b.parquet"], tmp_path / "store", log=lambda _m: None)
    enc, rows = ss.open_store(tmp_path / "store")
    assert n == 5 and rows["inchikey14"].tolist() == ["A", "B", "C", "X", "Y"]
    assert rows["ingest_lib"].tolist() == ["riken"] * 3 + ["isdb"] * 2 and enc.n_peaks.tolist() == [2] * 5


def test_encode_rows_peak_budget_and_v2_metadata():
    df = pd.DataFrame({"precursor_mz": [501.0, 501.0], "adduct": ["[M+H]+"] * 2,
                       "ms2_mzs": [list(np.linspace(30.0, 490.0, 300)), [50.0]],
                       "ms2_normalized_intensities": [list(np.linspace(1.0, 0.1, 300)), [1.0]],
                       "collision_energy_ev": [30.0, None]})
    enc = ss.encode_rows(df, max_peaks=160)
    assert enc.mz.shape == (2, 160) and enc.n_peaks.tolist() == [160, 1]
    assert enc.ce_known.tolist() == [1.0, 0.0] and enc.n_merged.tolist() == [1, 1]
    assert ss.encode_rows(df).mz.shape == (2, ss.MAX_PEAKS)


def test_encode_merged_counts_spectra_and_marks_ce_unknown():
    enc, ids = ss.encode_merged(_molecule_frame())
    counts = _molecule_frame().groupby("molecule_id", sort=False).size()
    assert enc.n_merged.tolist() == [counts[k] for k in ids]
    assert (enc.ce_known == 0).all()


def test_open_store_without_v2_fields_defaults_them(tmp_path):
    df = pd.DataFrame({"inchikey14": ["A"], "ingest_lib": ["x"], "precursor_mz": [101.0], "adduct": ["[M+H]+"],
                       "ms2_mzs": [[50.0]], "ms2_normalized_intensities": [[1.0]], "collision_energy_ev": [20.0]})
    df.to_parquet(tmp_path / "t.parquet")
    ss.build_store(tmp_path / "t.parquet", tmp_path / "store", log=lambda _m: None, max_peaks=160)
    enc, _rows = ss.open_store(tmp_path / "store")
    assert enc.mz.shape == (1, 160) and enc.ce_known.tolist() == [1.0]
    del enc  # Windows: a memory-mapped file cannot be deleted
    import gc
    gc.collect()
    (tmp_path / "store" / "ce_known.npy").unlink()
    (tmp_path / "store" / "n_merged.npy").unlink()
    enc, _rows = ss.open_store(tmp_path / "store")
    assert enc.ce_known.tolist() == [1.0] and enc.n_merged.tolist() == [1]
