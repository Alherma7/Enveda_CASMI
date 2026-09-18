"""Project-wide paths, constants, and the adduct mass-delta table.

Adduct mass deltas match the community top-1 CASMI 2026 solution's ADDUCTS
table (discussion/SOLUTIONS/0-339-top-1-4-channel-transformer-analog-ensemble.ipynb),
restricted to the ten adducts documented for the test set (data/dataset.txt).
"""
from pathlib import Path

RANDOM_STATE = 42
TOPN = 25

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_PARQUET = DATA_RAW_DIR / "train.parquet"
TEST_PARQUET = DATA_RAW_DIR / "test.parquet"
SAMPLE_SUBMISSION_CSV = DATA_RAW_DIR / "sample_submission.csv"

RDKIT_VERSION_REQUIRED = "2026.03.3"

ATOMIC_MASSES = {
    "H": 1.00782503207,
    "C": 12.0,
    "N": 14.0030740048,
    "O": 15.9949146196,
    "Na": 22.9897692809,
    "K": 38.96370668,
    "Cl": 34.96885268,
}
ELECTRON_MASS = 0.00054857990

PROTON_MASS = ATOMIC_MASSES["H"] - ELECTRON_MASS
WATER_MASS = 2 * ATOMIC_MASSES["H"] + ATOMIC_MASSES["O"]
AMMONIUM_MASS = ATOMIC_MASSES["N"] + 4 * ATOMIC_MASSES["H"]
FORMATE_MASS = ATOMIC_MASSES["C"] + 2 * ATOMIC_MASSES["H"] + 2 * ATOMIC_MASSES["O"]

# adduct name -> (n_multimer, charge, mass_delta)
# neutral_mass = (measured_mz * charge - mass_delta) / n_multimer
ADDUCTS: dict[str, tuple[int, int, float]] = {
    "[M+H]+": (1, 1, PROTON_MASS),
    "[M+NH4]+": (1, 1, AMMONIUM_MASS - ELECTRON_MASS),
    "[M-H2O+H]+": (1, 1, PROTON_MASS - WATER_MASS),
    "[M-2H2O+H]+": (1, 1, PROTON_MASS - 2 * WATER_MASS),
    "[M+Na]+": (1, 1, ATOMIC_MASSES["Na"] - ELECTRON_MASS),
    "[M+K]+": (1, 1, ATOMIC_MASSES["K"] - ELECTRON_MASS),
    "[M-H]-": (1, 1, -PROTON_MASS),
    "[M-H2O-H]-": (1, 1, -PROTON_MASS - WATER_MASS),
    "[M+CH2O2-H]-": (1, 1, FORMATE_MASS - PROTON_MASS),
    "[M+Cl]-": (1, 1, ATOMIC_MASSES["Cl"] + ELECTRON_MASS),
}
