import numpy as np

from src import config, features


def test_neutral_mass_round_trips_for_every_documented_adduct():
    true_neutral_mass = 300.123456
    for name, (n, z, delta) in config.ADDUCTS.items():
        mz = (true_neutral_mass * n + delta) / z
        result = features.neutral_mass(np.array([mz]), np.array([name]))
        assert np.isclose(result[0], true_neutral_mass, atol=1e-6), name


def test_neutral_mass_handles_mixed_adducts_in_one_call():
    # [M+H]+ delta = PROTON_MASS; [M-H]- delta = -PROTON_MASS
    proton = config.ADDUCTS["[M+H]+"][2]
    mz = np.array([100.0 + proton, 200.0 - proton])
    adduct = np.array(["[M+H]+", "[M-H]-"])

    result = features.neutral_mass(mz, adduct)

    assert np.allclose(result, [100.0, 200.0], atol=1e-6)


def test_neutral_mass_returns_nan_for_unknown_adduct():
    result = features.neutral_mass(np.array([100.0]), np.array(["[M+Unknown]+"]))
    assert np.isnan(result[0])
