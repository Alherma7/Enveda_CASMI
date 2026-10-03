import numpy as np
import pytest

from src import pubchem_channel as pc


def write_tier(directory, masses, smiles):
    encoded = [s.encode("ascii") for s in smiles]
    np.save(directory / "pc_mass.npy", np.asarray(masses, dtype=np.float64))
    np.save(directory / "pc_off.npy", np.concatenate([[0], np.cumsum([len(e) for e in encoded])]).astype(np.uint64))
    (directory / "pc_smiles.bin").write_bytes(b"".join(encoded))


def test_tier_window_returns_the_smiles_inside_the_ppm_window(tmp_path):
    write_tier(tmp_path, [100.0, 200.0, 200.001, 300.0], ["C", "CC", "CCC", "CCCC"])
    tier = pc.PubChemTier(tmp_path)
    assert len(tier) == 4
    assert tier.window(200.0, 10.0) == ["CC", "CCC"]
    assert tier.window(200.0, 1.0) == ["CC"]
    assert tier.window(250.0, 10.0) == []
    assert tier.window(float("nan"), 10.0) == []


def test_merge_slots_places_extra_items_at_the_slots():
    base = ["a", "b", "c", "d", "e"]
    assert pc.merge_slots(base, ["x", "y"], (2, 4), topn=7) == ["a", "x", "b", "y", "c", "d", "e"]


def test_merge_slots_keeps_rank_one_and_respects_topn():
    merged = pc.merge_slots(list("abcdef"), ["x", "y", "z"], pc.SLOTS_GENTLE, topn=6)
    assert merged == ["a", "b", "c", "x", "d", "e"]


def test_merge_slots_skips_extra_already_in_base_and_fills_when_base_runs_out():
    assert pc.merge_slots(["a"], ["a", "x", "y", "z"], (4,), topn=3) == ["a", "x", "y"]
    assert pc.merge_slots([], ["x", "y"], (4, 8), topn=25) == ["x", "y"]


def test_choose_slots_gate_and_threshold():
    params = pc.PubChemParams(lib_tau=0.8, rel_threshold=50.0)
    assert pc.choose_slots(0.85, 500.0, 0.0, params) is None
    assert pc.choose_slots(0.5, 100.0, 40.0, params) == "aggressive"
    assert pc.choose_slots(0.5, 80.0, 40.0, params) == "gentle"
    assert pc.choose_slots(0.5, 80.0, float("nan"), params) == "aggressive"
    assert pc.choose_slots(0.5, 1e9, 0.0, pc.PubChemParams()) == "gentle"  # default: never aggressive


def test_walk_orders_by_score_dedupes_by_key_and_skips_pool_keys():
    pytest.importorskip("rdkit")
    smiles = ["CCO", "OCC", "CCN", "not a smiles", "CCC"]  # CCO and OCC are the same structure
    scores = np.array([1.0, 5.0, 3.0, 9.0, -np.inf])
    listed = pc.walk(smiles, scores, n_keep=5)
    assert [s for _, s, _ in listed] == ["OCC", "CCN"]
    assert pc.walk(smiles, scores, n_keep=5, skip_keys={pc.plain_key("CCN")})[0][1] == "OCC"
    assert len(pc.walk(smiles, scores, n_keep=1)) == 1


def test_rank_window_matches_a_direct_fingerprint_score_and_two_passes_keep_the_best():
    pytest.importorskip("rdkit")
    from src import fingerprints

    smiles = ["CCO", "CCN", "c1ccccc1O", "CC(=O)O", "CCCC"]
    bits = np.arange(0, fingerprints.N_FULL, 7)
    target = fingerprints.full_fingerprint("c1ccccc1O")[bits].astype(np.float32)
    z = 4.0 * target - 2.0  # logits that prefer phenol's bits
    listed = pc.rank_window(smiles, z, bits, pc.PubChemParams(n_keep=3))
    assert listed[0][1] == "c1ccccc1O"
    assert listed[0][2] == pytest.approx(float(target @ z))
    two_pass = pc.rank_window(smiles, z, bits, pc.PubChemParams(n_keep=3, n_pass1=2))
    assert two_pass[0][1] == "c1ccccc1O" and len(two_pass) == 2


def test_apply_channel_merges_only_ungated_molecules_and_reports_counts():
    ranked = {"m1": ["a", "b", "c", "d"], "m2": ["a", "b"], "m3": ["a"]}
    lists = {"m1": [("x", "X", 9.0), ("y", "Y", 8.0)], "m2": [("x", "X", 9.0)], "m3": []}
    merged, smiles, stats = pc.apply_channel(ranked, lists, {"m1": 0.2, "m2": 0.95}, {"m1": 1.0, "m2": 1.0},
                                             pc.PubChemParams(), topn=25)
    assert merged["m1"] == ["a", "b", "c", "x", "d", "y"]
    assert merged["m2"] == ["a", "b"] and merged["m3"] == ["a"]
    assert smiles == {"x": "X", "y": "Y"}
    assert stats == {"untouched": 1, "gentle": 1, "aggressive": 0, "empty": 1}


def test_pubchem_lists_single_process(tmp_path):
    pytest.importorskip("rdkit")
    from src import fingerprints

    write_tier(tmp_path, [46.04186, 46.04187, 78.0], ["CCO", "COC", "c1ccccc1"])
    bits = np.arange(0, fingerprints.N_FULL, 5)
    z = fingerprints.full_fingerprint("COC")[bits].astype(np.float32) * 2 - 1
    out = pc.pubchem_lists([("m", 46.04186, z, frozenset())], tmp_path, bits, pc.PubChemParams(ppm_window=10.0), workers=1,
                           log=lambda _m: None)
    assert [s for _, s, _ in out["m"]] == ["COC", "CCO"]
