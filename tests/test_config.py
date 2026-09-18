from src import config

REQUIRED_TEST_ADDUCTS = {
    "[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+",
    "[M+K]+", "[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-",
}


def test_adducts_cover_all_ten_documented_test_adducts():
    assert set(config.ADDUCTS.keys()) == REQUIRED_TEST_ADDUCTS


def test_adducts_are_all_single_charge_single_multimer():
    for name, (n, z, delta) in config.ADDUCTS.items():
        assert n == 1, f"{name} has unexpected multimer count {n}"
        assert z == 1, f"{name} has unexpected charge {z}"
        assert isinstance(delta, float)


def test_rdkit_version_required_matches_pinned_version():
    assert config.RDKIT_VERSION_REQUIRED == "2026.03.3"


def test_topn_is_25():
    assert config.TOPN == 25
