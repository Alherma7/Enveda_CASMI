import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import channel2, config, fpnet, submission
from src import pool as pool_mod

CHANNEL2_ONLY = dataclasses.replace(channel2.SHIPPED_PARAMS, v=0.0)
"""Shipped params without the FPNet term, for fixtures that carry no FPNet weights."""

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


# Two SMILES of one metric identity (official metric v14 doctest pair: same skeleton, one stereocentre).
ENONE_STEREO = "C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1"
ENONE_FLAT = "C=C(C)C1CCC2CCC(=O)C=C2C1"


def test_format_submission_metric_dedup_drops_repeated_identities_and_refills():
    keys = {"m1": ["A", "B", "C", "D"]}
    lookup = {"A": ENONE_STEREO, "B": ENONE_FLAT, "C": "CCO", "D": "CCC"}

    plain = submission.format_submission(["m1"], keys, lookup, topn=3)
    deduped = submission.format_submission(["m1"], keys, lookup, topn=3, metric_dedup=True)

    assert plain["smiles"].tolist() == [f"{ENONE_STEREO};{ENONE_FLAT};CCO"]  # default: unchanged
    assert deduped["smiles"].tolist() == [f"{ENONE_STEREO};CCO;CCC"]


def test_metric_dedup_never_moves_a_surviving_candidate_down():
    smiles = ["CCO", ENONE_FLAT, "OCC", "CCC", ENONE_STEREO, "not a smiles", "CCCC", "not a smiles"]

    kept = submission.dedup_by_metric_key(smiles)

    assert kept == ["CCO", ENONE_FLAT, "CCC", "not a smiles", "CCCC", "not a smiles"]  # unparseable: left alone
    assert all(kept.index(s) <= smiles.index(s) for s in kept)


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


def test_shipped_channel2_params_use_fpnet_at_v4():
    from src import channel2

    assert channel2.SHIPPED_PARAMS == channel2.Channel2Params(
        analog_window_da=200.0, n_analog=100, sim_power=1.0, w=16.0, gate_tau=0.8, v=4.0
    )


def _channel2_fixture(tmp_path):
    """train/test parquet + a 3-structure pool; returns (train, test, pool_dir)."""
    from src import pool as pool_mod

    train = pd.DataFrame(
        {
            "ingest_lib": ["lib"] * 2,
            "adduct": ["[M+H]+"] * 2,
            "inchikey14": ["AAAA", "RRRR"],
            "normalized_smiles": ["CCO", "CCCO"],
            "precursor_mz": [100.0 + PROTON, 86.0 + PROTON],
            "num_peaks": [2, 2],
            "ms2_mzs": [[50.0, 60.0], [60.0, 90.0]],
            "ms2_normalized_intensities": [[1.0, 0.5], [1.0, 0.5]],
            "collision_energy_ev": [[20.0]] * 2,
        }
    )
    test = pd.DataFrame(
        {
            "molecule_id": ["m1", "m2", "m3"],
            "precursor_mz": [100.0 + PROTON, 200.0 + PROTON, 50.0],
            "adduct": ["[M+H]+", "[M+H]+", "[M+2H]2+"],
            "ms2_mzs": [[50.0, 60.0], [74.0, 104.0], [40.0]],
            "ms2_normalized_intensities": [[1.0, 0.5], [1.0, 0.5], [1.0]],
            "ionization_mode": ["positive"] * 3,
        }
    )
    train.to_parquet(tmp_path / "train.parquet")
    test.to_parquet(tmp_path / "test.parquet")
    dense = np.zeros((3, 2048), np.uint8)
    dense[0, [1, 2]] = 1
    dense[1, [1, 2]] = 1
    dense[2, [1, 2, 3]] = 1
    frame = pd.DataFrame(
        {
            "inchikey14": ["AAAA", "RRRR", "XXXX"],
            "smiles": ["CCO", "CCCO", "CCCCO"],
            "neutral_mass": [100.0, 86.0, 200.0],
            "source": ["train", "train", "coconut"],
        }
    )
    pool_mod.save_pool(frame, np.packbits(dense, axis=1), tmp_path / "pool")
    return tmp_path / "train.parquet", tmp_path / "test.parquet", tmp_path / "pool"


def test_build_channel2_submission_end_to_end(tmp_path):
    train, test, pool_dir = _channel2_fixture(tmp_path)
    result = submission.build_channel2_submission(train, test, pool_dir, params=CHANNEL2_ONLY, topn=3, log=lambda _m: None)

    assert result["molecule_id"].tolist() == ["m1", "m2", "m3"]
    assert result.loc[0, "smiles"].split(";")[0] == "CCO"  # library match
    assert result.loc[1, "smiles"].split(";")[0] == "CCCCO"  # the only pool candidate in m2's window
    assert result.loc[2, "smiles"] == submission.FALLBACK_SMILES
    assert (result["smiles"].str.len() > 0).all()


def test_build_channel2_submission_metric_dedup_leaves_lists_without_repeats_alone(tmp_path):
    train, test, pool_dir = _channel2_fixture(tmp_path)
    kwargs = dict(params=CHANNEL2_ONLY, topn=3, log=lambda _m: None)

    plain = submission.build_channel2_submission(train, test, pool_dir, **kwargs)
    deduped = submission.build_channel2_submission(train, test, pool_dir, metric_dedup=True, **kwargs)

    pd.testing.assert_frame_equal(deduped, plain)  # CCO, CCCO, CCCCO are three identities


def test_channel2_submission_held_out_structure_is_unreachable(tmp_path):
    """Diagnostic Class-2 condition: a held-out molecule's train spectra, analog, padding entry and
    train-only pool row all disappear, so its structure can never be suggested."""
    train, test, pool_dir = _channel2_fixture(tmp_path)
    result = submission.build_channel2_submission(train, test, pool_dir, params=CHANNEL2_ONLY, topn=3,
                                                  log=lambda _m: None, held_out=frozenset({"AAAA"}))
    assert all("CCO" not in s.split(";") for s in result["smiles"][:2])  # m3 gets FALLBACK_SMILES
    assert result.loc[0, "smiles"].split(";")[0] == "CCCO"  # nearest-mass padding from what is left


def test_channel2_submission_prefers_train_smiles_over_pool_smiles(tmp_path):
    # a structure in both train and COCONUT: the pool row carries COCONUT's SMILES, but the
    # metric's tautomer canonicalization can map the two forms to different keys (0.7% of
    # overlapping structures), so the submission must send train's own SMILES
    from src import pool as pool_mod

    train = pd.DataFrame(
        {
            "ingest_lib": ["lib"],
            "adduct": ["[M+H]+"],
            "inchikey14": ["AAAA"],
            "normalized_smiles": ["TRAIN_FORM"],
            "precursor_mz": [100.0 + PROTON],
            "num_peaks": [2],
            "ms2_mzs": [[50.0, 60.0]],
            "ms2_normalized_intensities": [[1.0, 0.5]],
            "collision_energy_ev": [[20.0]],
        }
    )
    test = pd.DataFrame(
        {
            "molecule_id": ["m1"],
            "precursor_mz": [100.0 + PROTON],
            "adduct": ["[M+H]+"],
            "ms2_mzs": [[50.0, 60.0]],
            "ms2_normalized_intensities": [[1.0, 0.5]],
        }
    )
    train.to_parquet(tmp_path / "train.parquet")
    test.to_parquet(tmp_path / "test.parquet")
    frame = pd.DataFrame(
        {"inchikey14": ["AAAA"], "smiles": ["COCONUT_FORM"], "neutral_mass": [100.0], "source": ["coconut"]}
    )
    pool_mod.save_pool(frame, np.zeros((1, 256), np.uint8), tmp_path / "pool")

    result = submission.build_channel2_submission(
        tmp_path / "train.parquet", tmp_path / "test.parquet", tmp_path / "pool", params=CHANNEL2_ONLY, topn=3,
        log=lambda _m: None,
    )

    assert result.loc[0, "smiles"].split(";")[0] == "TRAIN_FORM"


def test_channel2_submission_with_v_requires_weights(tmp_path):
    train, test, pool_dir = _channel2_fixture(tmp_path)
    params = dataclasses.replace(channel2.SHIPPED_PARAMS, v=1.0)
    with pytest.raises(FileNotFoundError):
        submission.build_channel2_submission(train, test, pool_dir, params=params, topn=3, log=lambda _m: None)
    with pytest.raises(FileNotFoundError):
        submission.build_channel2_submission(train, test, pool_dir, params=params, topn=3, log=lambda _m: None,
                                             fpnet_checkpoint=tmp_path / "missing.pt")


def test_channel2_submission_runs_with_a_tiny_fpnet(tmp_path):
    train, test, pool_dir = _channel2_fixture(tmp_path)
    model = fpnet.FPNet(8, d=16, layers=1, heads=2)
    fpnet.save_checkpoint(tmp_path / "w.pt", model, np.arange(8))
    np.save(pool_dir / pool_mod.FPNET_FP_FILE, np.zeros((3, 1), np.uint8))
    params = dataclasses.replace(channel2.SHIPPED_PARAMS, v=1.0)
    result = submission.build_channel2_submission(train, test, pool_dir, params=params, topn=3, log=lambda _m: None,
                                                  fpnet_checkpoint=tmp_path / "w.pt")
    assert result["molecule_id"].tolist() == ["m1", "m2", "m3"]
    assert result.loc[0, "smiles"].split(";")[0] == "CCO"  # confident library match stays first
    np.save(pool_dir / pool_mod.FPNET_FP_FILE, np.zeros((3, 2), np.uint8))
    with pytest.raises(ValueError):
        submission.build_channel2_submission(train, test, pool_dir, params=params, topn=3, log=lambda _m: None,
                                             fpnet_checkpoint=tmp_path / "w.pt")


def test_channel2_submission_reads_the_named_fpnet_fingerprints(tmp_path):
    train, test, pool_dir = _channel2_fixture(tmp_path)
    model = fpnet.FPNet(8, d=16, layers=1, heads=2)
    fpnet.save_checkpoint(tmp_path / "w.pt", model, np.arange(8))
    np.save(pool_dir / "fp_public.npy", np.zeros((3, 1), np.uint8))  # no default fp_fpnet.npy in the pool dir
    params = dataclasses.replace(channel2.SHIPPED_PARAMS, v=1.0)
    result = submission.build_channel2_submission(train, test, pool_dir, params=params, topn=3, log=lambda _m: None,
                                                  fpnet_checkpoint=tmp_path / "w.pt", fpnet_fp_name="fp_public.npy")
    assert result["molecule_id"].tolist() == ["m1", "m2", "m3"]
    with pytest.raises(FileNotFoundError):
        submission.build_channel2_submission(train, test, pool_dir, params=params, topn=3, log=lambda _m: None,
                                             fpnet_checkpoint=tmp_path / "w.pt")


def test_channel2_submission_averages_single_and_merged_fpnet_views(tmp_path):
    train, test, pool_dir = _channel2_fixture(tmp_path)
    for name, nbits in (("s.pt", 8), ("m.pt", 8), ("other.pt", 16)):
        fpnet.save_checkpoint(tmp_path / name, fpnet.FPNet(nbits, d=16, layers=1, heads=2), np.arange(nbits))
    np.save(pool_dir / "fp_public.npy", np.zeros((3, 1), np.uint8))
    params = dataclasses.replace(channel2.SHIPPED_PARAMS, v=1.0)
    result = submission.build_channel2_submission(
        train, test, pool_dir, params=params, topn=3, log=lambda _m: None, fpnet_fp_name="fp_public.npy",
        fpnet_views=[(tmp_path / "s.pt", "single"), (tmp_path / "m.pt", "merged")])
    assert result["molecule_id"].tolist() == ["m1", "m2", "m3"]
    with pytest.raises(ValueError):
        submission.build_channel2_submission(
            train, test, pool_dir, params=params, topn=3, log=lambda _m: None, fpnet_fp_name="fp_public.npy",
            fpnet_views=[(tmp_path / "s.pt", "single"), (tmp_path / "other.pt", "merged")])


def test_channel2_submission_rejects_views_with_different_bit_selections(tmp_path):
    train, test, pool_dir = _channel2_fixture(tmp_path)
    fpnet.save_checkpoint(tmp_path / "a.pt", fpnet.FPNet(8, d=16, layers=1, heads=2), np.arange(8))
    fpnet.save_checkpoint(tmp_path / "b.pt", fpnet.FPNet(8, d=16, layers=1, heads=2), np.arange(8) + 100)
    np.save(pool_dir / "fp_public.npy", np.zeros((3, 1), np.uint8))
    params = dataclasses.replace(channel2.SHIPPED_PARAMS, v=1.0)
    with pytest.raises(ValueError, match="bit"):
        submission.build_channel2_submission(
            train, test, pool_dir, params=params, topn=3, log=lambda _m: None, fpnet_fp_name="fp_public.npy",
            fpnet_views=[(tmp_path / "a.pt", "single"), (tmp_path / "b.pt", "merged")])


def test_channel2_submission_rejects_a_missing_ranker_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        submission.build_channel2_submission(tmp_path / "train.parquet", tmp_path / "test.parquet", tmp_path,
                                             ranker_path=tmp_path / "missing_ranker.txt")


def test_channel2_submission_runs_with_fpnet_and_a_ranker(tmp_path):
    # the FPNet loop's own local `model` once shadowed the ranker (Task 4 of the ranker plan)
    from src import ranker
    from tests.test_ranker import synthetic

    train, test, pool_dir = _channel2_fixture(tmp_path)
    fpnet.save_checkpoint(tmp_path / "w.pt", fpnet.FPNet(8, d=16, layers=1, heads=2), np.arange(8))
    np.save(pool_dir / pool_mod.FPNET_FP_FILE, np.zeros((3, 1), np.uint8))
    ranker.save(ranker.train(synthetic(n_groups=60), num_boost_round=5), tmp_path / "ranker.txt")
    params = dataclasses.replace(channel2.SHIPPED_PARAMS, v=1.0)
    result = submission.build_channel2_submission(train, test, pool_dir, params=params, topn=3, log=lambda _m: None,
                                                  fpnet_checkpoint=tmp_path / "w.pt", ranker_path=tmp_path / "ranker.txt")
    assert result["molecule_id"].tolist() == ["m1", "m2", "m3"]
    assert result.loc[0, "smiles"].split(";")[0] == "CCO"  # confident library match stays first


def test_channel2_submission_rejects_a_missing_mist_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        submission.build_channel2_submission(tmp_path / "train.parquet", tmp_path / "test.parquet", tmp_path,
                                             mist_checkpoint=tmp_path / "missing_mist.pt")


@pytest.mark.skipif(not Path("models/mist/mist_msg.pt").exists(), reason="MIST checkpoint not extracted")
def test_channel2_submission_runs_with_the_mist_view(tmp_path):
    from src import mist_view

    train, test, pool_dir = _channel2_fixture(tmp_path)
    assets = [mist_view.formula_and_morgan(s) for s in pool_mod.load_pool(pool_dir).smiles]
    np.save(pool_dir / mist_view.FORMULA_FILE, np.array([f for f, _ in assets], dtype=str))
    np.save(pool_dir / mist_view.MORGAN_FILE, np.stack([m for _, m in assets]))
    result = submission.build_channel2_submission(train, test, pool_dir, params=CHANNEL2_ONLY, topn=3, log=lambda _m: None,
                                                  mist_checkpoint=Path("models/mist/mist_msg.pt"))
    assert result.loc[0, "smiles"].split(";")[0] == "CCO"
    assert result.loc[1, "smiles"].split(";")[0] == "CCCCO"


def test_evidence_features_same_through_submission_path(tmp_path, monkeypatch):
    from src import ranker_features
    train, test, pool_dir = _channel2_fixture(tmp_path)
    seen = []
    real = ranker_features.candidate_features
    monkeypatch.setattr(ranker_features, "candidate_features", lambda *a, **k: seen.append(real(*a, **k)) or seen[-1])

    class Stub:  # a "model" that uses evidence and returns the formula score
        best_iteration = 0

        def feature_name(self):
            return ["formula_score", "frag_score"]

        def num_trees(self):
            return 1

        def predict(self, x, num_iteration=None):
            return x[:, 0]

    monkeypatch.setattr("src.ranker.load", lambda path, feature_names=None: Stub())
    (tmp_path / "m.txt").write_text("stub")
    result = submission.build_channel2_submission(train, test, pool_dir, params=CHANNEL2_ONLY, topn=3,
                                                  log=lambda _m: None, ranker_path=tmp_path / "m.txt")
    assert seen and all("frag_score" in f.columns for f in seen)
    formula = submission.build_channel2_submission(train, test, pool_dir, params=CHANNEL2_ONLY, topn=3, log=lambda _m: None)
    assert result["smiles"].tolist() == formula["smiles"].tolist()  # model = formula score + pinned order = formula


def test_channel2_submission_accepts_a_seed_bag(tmp_path):
    from src import ranker
    from tests.test_ranker import synthetic

    train, test, pool_dir = _channel2_fixture(tmp_path)
    paths = []
    for seed in (0, 1):
        path = tmp_path / f"r{seed}.txt"
        ranker.save(ranker.train(synthetic(n_groups=60, seed=seed), num_boost_round=5), path)
        paths.append(path)
    result = submission.build_channel2_submission(train, test, pool_dir, params=CHANNEL2_ONLY, topn=3,
                                                  log=lambda _m: None, ranker_path=paths)
    assert result.loc[0, "smiles"].split(";")[0] == "CCO"
    with pytest.raises(FileNotFoundError):
        submission.build_channel2_submission(train, test, pool_dir, params=CHANNEL2_ONLY, topn=3, log=lambda _m: None,
                                             ranker_path=[paths[0], tmp_path / "missing.txt"])


def test_channel2_submission_with_u_requires_the_isdb_library(tmp_path):
    train, test, pool_dir = _channel2_fixture(tmp_path)
    params = dataclasses.replace(CHANNEL2_ONLY, u=8.0)
    with pytest.raises(FileNotFoundError):
        submission.build_channel2_submission(train, test, pool_dir, params=params, topn=3, log=lambda _m: None)


def test_channel2_submission_with_isdb_library_runs(tmp_path):
    train, test, pool_dir = _channel2_fixture(tmp_path)
    pd.DataFrame({"inchikey14": ["AAAA", "XXXX"], "precursor_mz": [101.0, 201.0],
                  "ms2_mzs": [[50.0, 60.0], [70.0, 80.0]], "ms2_normalized_intensities": [[1.0, 0.5], [1.0, 0.5]]}
                 ).to_parquet(tmp_path / "isdb.parquet")
    base = submission.build_channel2_submission(train, test, pool_dir, params=CHANNEL2_ONLY, topn=3, log=lambda _m: None)
    with_u = submission.build_channel2_submission(train, test, pool_dir, params=dataclasses.replace(CHANNEL2_ONLY, u=8.0),
                                                  topn=3, log=lambda _m: None, simlib_path=tmp_path / "isdb.parquet")
    assert with_u["molecule_id"].tolist() == base["molecule_id"].tolist()


def _pubchem_tier(directory, masses, smiles):
    directory.mkdir()
    encoded = [s.encode("ascii") for s in smiles]
    np.save(directory / "pc_mass.npy", np.asarray(masses, dtype=np.float64))
    np.save(directory / "pc_off.npy", np.concatenate([[0], np.cumsum([len(e) for e in encoded])]).astype(np.uint64))
    (directory / "pc_smiles.bin").write_bytes(b"".join(encoded))
    return directory


def test_channel2_submission_inserts_pubchem_only_structures_for_ungated_molecules(tmp_path):
    pytest.importorskip("rdkit")
    from src import pubchem_channel

    train, test, pool_dir = _channel2_fixture(tmp_path)
    model = fpnet.FPNet(8, d=16, layers=1, heads=2)
    fpnet.save_checkpoint(tmp_path / "w.pt", model, np.arange(8))
    np.save(pool_dir / pool_mod.FPNET_FP_FILE, np.zeros((3, 1), np.uint8))
    # one PubChem-only structure in m1's window (library hit: untouched) and two in m2's (no library hit)
    tier = _pubchem_tier(tmp_path / "tier", [100.0, 200.0, 200.0], ["CCN", "CCCCN", "CCCCCN"])
    params = dataclasses.replace(channel2.SHIPPED_PARAMS, v=1.0)
    kwargs = dict(params=params, topn=3, log=lambda _m: None, fpnet_checkpoint=tmp_path / "w.pt")
    base = submission.build_channel2_submission(train, test, pool_dir, **kwargs)
    result = submission.build_channel2_submission(
        train, test, pool_dir, pubchem_dir=tier, pubchem_workers=1,
        pubchem_params=pubchem_channel.PubChemParams(slots_gentle=(2, 3)), **kwargs)

    assert result.loc[0, "smiles"] == base.loc[0, "smiles"]  # m1: library match >= lib_tau, list untouched
    m2 = result.loc[1, "smiles"].split(";")
    assert m2[0] == "CCCCO" and set(m2[1:]) == {"CCCCN", "CCCCCN"}  # pool answer keeps rank 1, PubChem at slots 2-3
    assert result.loc[2, "smiles"] == submission.FALLBACK_SMILES


def test_channel2_submission_metric_dedup_with_the_pubchem_channel(tmp_path):
    """A PubChem-only structure that is the pool answer under another SMILES ("OCCCC" = "CCCCO") must not take a
    second slot, and the list is still full afterwards."""
    pytest.importorskip("rdkit")
    from src import evaluate, pubchem_channel

    train, test, pool_dir = _channel2_fixture(tmp_path)
    model = fpnet.FPNet(8, d=16, layers=1, heads=2)
    fpnet.save_checkpoint(tmp_path / "w.pt", model, np.arange(8))
    np.save(pool_dir / pool_mod.FPNET_FP_FILE, np.zeros((3, 1), np.uint8))
    tier = _pubchem_tier(tmp_path / "tier", [200.0, 200.0, 200.0], ["OCCCC", "CCCCN", "CCCCCN"])
    kwargs = dict(params=dataclasses.replace(channel2.SHIPPED_PARAMS, v=1.0), topn=3, log=lambda _m: None,
                  fpnet_checkpoint=tmp_path / "w.pt", pubchem_dir=tier, pubchem_workers=1,
                  pubchem_params=pubchem_channel.PubChemParams(slots_gentle=(2, 3)))

    plain = submission.build_channel2_submission(train, test, pool_dir, **kwargs).loc[1, "smiles"].split(";")
    deduped = submission.build_channel2_submission(train, test, pool_dir, metric_dedup=True, **kwargs).loc[1, "smiles"].split(";")

    keys = [evaluate.canonicalize_to_inchikey14(smiles) for smiles in deduped]
    assert deduped[0] == plain[0] == "CCCCO"
    assert len(deduped) == 3 and len(set(keys)) == 3
    assert "OCCCC" not in deduped


def test_channel2_submission_pubchem_only_probe_lists_nothing_but_pubchem_structures(tmp_path):
    pytest.importorskip("rdkit")
    from src import pubchem_channel

    train, test, pool_dir = _channel2_fixture(tmp_path)
    fpnet.save_checkpoint(tmp_path / "w.pt", fpnet.FPNet(8, d=16, layers=1, heads=2), np.arange(8))
    np.save(pool_dir / pool_mod.FPNET_FP_FILE, np.zeros((3, 1), np.uint8))
    tier = _pubchem_tier(tmp_path / "tier", [100.0, 200.0, 200.0], ["CCN", "CCCCN", "CCCCCN"])
    result = submission.build_channel2_submission(
        train, test, pool_dir, params=dataclasses.replace(channel2.SHIPPED_PARAMS, v=1.0), topn=3, log=lambda _m: None,
        fpnet_checkpoint=tmp_path / "w.pt", pubchem_dir=tier, pubchem_workers=1,
        pubchem_params=pubchem_channel.PubChemParams(only=True, n_keep=3))

    assert result.loc[0, "smiles"] == "CCN"  # m1 has a library match: the gate is ignored, its pool answer is gone
    assert set(result.loc[1, "smiles"].split(";")) == {"CCCCN", "CCCCCN"}  # no pool candidate, no padding
    assert result.loc[2, "smiles"] == submission.FALLBACK_SMILES


def test_channel2_submission_pubchem_channel_needs_fpnet(tmp_path):
    train, test, pool_dir = _channel2_fixture(tmp_path)
    tier = _pubchem_tier(tmp_path / "tier", [200.0], ["CCCCN"])
    with pytest.raises(ValueError):
        submission.build_channel2_submission(train, test, pool_dir, params=CHANNEL2_ONLY, topn=3, log=lambda _m: None,
                                             pubchem_dir=tier)


def test_channel2_submission_with_ranker_u_requires_the_isdb_library(tmp_path):
    train, test, pool_dir = _channel2_fixture(tmp_path)
    params = dataclasses.replace(CHANNEL2_ONLY, ranker_u=0.5)
    with pytest.raises(FileNotFoundError):
        submission.build_channel2_submission(train, test, pool_dir, params=params, topn=3, log=lambda _m: None)


def test_channel2_submission_with_ranker_pop_requires_the_popularity_table(tmp_path):
    train, test, pool_dir = _channel2_fixture(tmp_path)
    params = dataclasses.replace(CHANNEL2_ONLY, ranker_pop=0.15)
    with pytest.raises(FileNotFoundError):
        submission.build_channel2_submission(train, test, pool_dir, params=params, topn=3, log=lambda _m: None)
