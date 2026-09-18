"""Spectrum and precursor feature engineering."""
import numpy as np

from src import config


def neutral_mass(mz: np.ndarray, adduct: np.ndarray) -> np.ndarray:
    """Convert measured precursor m/z to neutral monoisotopic mass.

    neutral_mass = (mz * charge - mass_delta) / n_multimer, using
    `config.ADDUCTS`. Rows with an adduct outside that table return NaN.

    Coverage note: `config.ADDUCTS` covers exactly the ten adducts used by
    the competition's TEST set (per `data/dataset.txt`) — this is an
    intentional YAGNI scope, not an oversight. The full training set has
    121 distinct adduct values; the ten in `config.ADDUCTS` cover only
    ~85.7% of train rows. The remainder (mostly multimer adducts such as
    `[2M+Na]+`, `[2M+H]+`, `[2M-H]-`, none of which appear in the test set)
    will return NaN here — that is expected, not a bug, if this function is
    ever run over the full training set. `config.ADDUCTS`'s
    `(n_multimer, charge, mass_delta)` shape already supports multimers;
    add entries for them only if a later task actually needs train-set
    coverage.
    """
    mz = np.asarray(mz, dtype=np.float64)
    adduct = np.asarray(adduct, dtype=object)
    out = np.full(len(mz), np.nan, dtype=np.float64)
    for name, (n, z, delta) in config.ADDUCTS.items():
        mask = adduct == name
        if mask.any():
            out[mask] = (mz[mask] * z - delta) / n
    return out
