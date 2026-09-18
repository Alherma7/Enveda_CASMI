"""Spectrum and precursor feature engineering."""
import numpy as np

from src import config


def neutral_mass(mz: np.ndarray, adduct: np.ndarray) -> np.ndarray:
    """Convert measured precursor m/z to neutral monoisotopic mass.

    neutral_mass = (mz * charge - mass_delta) / n_multimer, using
    `config.ADDUCTS`. Rows with an adduct outside that table return NaN.
    """
    mz = np.asarray(mz, dtype=np.float64)
    adduct = np.asarray(adduct, dtype=object)
    out = np.full(len(mz), np.nan, dtype=np.float64)
    for name, (n, z, delta) in config.ADDUCTS.items():
        mask = adduct == name
        if mask.any():
            out[mask] = (mz[mask] * z - delta) / n
    return out
