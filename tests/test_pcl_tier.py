import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from src import pool as pool_mod
from src import pubchem_channel as pc

_SPEC = importlib.util.spec_from_file_location(
    "build_pcl_tier", Path(__file__).resolve().parent.parent / "scripts" / "build_pcl_tier.py")
build_pcl_tier = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(build_pcl_tier)


def test_tier_round_trips_rows_sorted_by_mass_and_windows_like_a_direct_search(tmp_path):
    rng = np.random.default_rng(0)
    masses = rng.uniform(150, 900, size=500)
    masses[10] = masses[11]  # a tie keeps the parquet order (stable sort)
    frame = pd.DataFrame({"inchikey14": [f"K{i:013d}" for i in range(500)],
                          "smiles": ["C" * (1 + i % 7) + f"O{i}" for i in range(500)],
                          "neutral_mass": masses})
    assert build_pcl_tier.write_tier(frame, tmp_path) == 500
    tier = pc.PubChemTier(tmp_path)
    assert len(tier) == 500
    assert np.all(np.diff(tier.mass) >= 0)
    expected = frame.sort_values("neutral_mass", kind="stable")
    assert np.array_equal(tier.mass, expected["neutral_mass"].to_numpy())
    assert tier.window(500.0, 1e6) == expected["smiles"].tolist()  # a window spanning every row
    for target in rng.uniform(150, 900, size=200):
        tol = target * 8.5 / 1e6
        direct = expected[(expected.neutral_mass >= target - tol) & (expected.neutral_mass <= target + tol)]
        assert tier.window(target, 8.5) == direct["smiles"].tolist()


def test_tier_window_rule_matches_pool_window(tmp_path):
    masses = np.array([300.0, 300.002, 300.0025, 300.004, 301.0])
    frame = pd.DataFrame({"inchikey14": list("ABCDE"), "smiles": ["C", "CC", "CCC", "CCCC", "CCCCC"],
                          "neutral_mass": masses})
    build_pcl_tier.write_tier(frame, tmp_path)
    tier = pc.PubChemTier(tmp_path)
    pool = pool_mod.CandidatePool(inchikey14=frame["inchikey14"].to_numpy(), smiles=frame["smiles"].to_numpy(),
                                  neutral_mass=masses, source=np.array(["x"] * 5), fingerprints=np.zeros((5, 1), dtype=np.uint8))
    for target in (300.0, 300.0021, 300.003):
        assert tier.window(target, 8.5) == list(frame["smiles"].to_numpy()[pool_mod.window(pool, target, 8.5)])
