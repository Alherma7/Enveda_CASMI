import numpy as np
import pandas as pd

from src import config, submission

PROTON = config.ADDUCTS["[M+H]+"][2]


def _structure_table():
    return pd.DataFrame(
        {"inchikey14": ["A", "B", "C", "D"], "neutral_mass": [100.0, 100.5, 101.0, 200.0]}
    )


def test_pad_with_nearest_mass_fills_by_distance_and_skips_existing_keys():
    padded = submission.pad_with_nearest_mass(["B"], 100.9, _structure_table(), topn=3)

    assert padded == ["B", "C", "A"]


def test_pad_with_nearest_mass_leaves_full_list_and_nan_mass_alone():
    table = _structure_table()

    assert submission.pad_with_nearest_mass(["D", "A"], 100.0, table, topn=2) == ["D", "A"]
    assert submission.pad_with_nearest_mass(["D"], np.nan, table, topn=3) == ["D"]


def test_format_submission_one_row_per_molecule_and_never_empty():
    frame = submission.format_submission(
        ["m1", "m1", "m2", "m3"],
        {"m1": ["A", "B", "ZZZ"], "m2": ["ZZZ"]},
        {"A": "CC", "B": "CCC"},
        topn=25,
    )

    assert frame["molecule_id"].tolist() == ["m1", "m2", "m3"]
    assert frame["smiles"].tolist() == ["CC;CCC", submission.FALLBACK_SMILES, submission.FALLBACK_SMILES]


def test_molecule_masses_takes_median_and_ignores_unknown_adducts():
    test_df = pd.DataFrame(
        {
            "molecule_id": ["m1", "m1", "m2"],
            "precursor_mz": [100.0 + PROTON, 100.0 + PROTON, 50.0],
            "adduct": ["[M+H]+", "[M+2H]2+", "[M+2H]2+"],
        }
    )

    masses = submission.molecule_masses(test_df)

    assert np.isclose(masses["m1"], 100.0)
    assert np.isnan(masses["m2"])


def test_build_channel1_submission_end_to_end(tmp_path):
    train = pd.DataFrame(
        {
            "ingest_lib": ["lib"] * 3,
            "adduct": ["[M+H]+"] * 3,
            "inchikey14": ["AAAA", "BBBB", "CCCC"],
            "normalized_smiles": ["CCO", "CCN", "CCCCCC"],
            "precursor_mz": [100.0 + PROTON, 100.0 + PROTON, 300.0 + PROTON],
            "num_peaks": [2, 2, 2],
            "ms2_mzs": [[50.0, 60.0], [90.0, 95.0], [150.0, 160.0]],
            "ms2_normalized_intensities": [[1.0, 0.5], [1.0, 0.5], [1.0, 0.5]],
            "collision_energy_ev": [[20.0]] * 3,
        }
    )
    test = pd.DataFrame(
        {
            "molecule_id": ["m1", "m2"],
            "precursor_mz": [100.0 + PROTON, 50.0],
            "adduct": ["[M+H]+", "[M+2H]2+"],
            "ms2_mzs": [[50.0, 60.0], [40.0]],
            "ms2_normalized_intensities": [[1.0, 0.5], [1.0]],
        }
    )
    train.to_parquet(tmp_path / "train.parquet")
    test.to_parquet(tmp_path / "test.parquet")

    frame = submission.build_channel1_submission(
        tmp_path / "train.parquet", tmp_path / "test.parquet", topn=3, log=lambda _msg: None
    )

    assert frame["molecule_id"].tolist() == ["m1", "m2"]
    # exact spectral match first, the other same-mass structure next, then nearest-mass padding
    assert frame.loc[0, "smiles"] == "CCO;CCN;CCCCCC"
    assert frame.loc[1, "smiles"] == submission.FALLBACK_SMILES
