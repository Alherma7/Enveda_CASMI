"""Analog search for Channel 2 (spec Section 1, step 3): one
representative spectrum per train structure, searched within ±window_da
of the query's neutral mass with max(plain, mass-shifted) entropy
similarity. Reproduces the top-1 public solution's `build_rep` +
`analog_sim` (RESOURCES.md, "Comparable projects").
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import fastsim, features, similarity
from src.pool import CandidatePool


@dataclass
class AnalogIndex:
    inchikey14: np.ndarray
    neutral_mass: np.ndarray
    store: fastsim.PeakStore
    fingerprints: np.ndarray


def representative_rows(meta: pd.DataFrame) -> pd.Index:
    """Per `inchikey14`, the row (label) with the most raw peaks among rows
    whose adduct is in `config.ADDUCTS` -- top-1's "richest spectrum"."""
    mass = features.neutral_mass(meta["precursor_mz"].to_numpy(), meta["adduct"].to_numpy())
    valid = meta.loc[~np.isnan(mass), ["inchikey14", "num_peaks"]]
    if valid.empty:
        return pd.Index([], dtype=np.int64)
    best = valid.groupby("inchikey14", sort=False)["num_peaks"].idxmax()
    return pd.Index(np.sort(best.to_numpy()))


def build_analog_index(
    rep_df: pd.DataFrame,
    pool: CandidatePool,
    intensity_floor: float = 0.002,
    max_peaks: int = 256,
    intensity_power: float = 1.0,
) -> AnalogIndex:
    """Clean each representative (precursor+2 Da strip included) and pack
    them in neutral-mass order. Structures missing from the pool are dropped
    -- they have no fingerprint to propagate to candidates."""
    mass = features.neutral_mass(rep_df["precursor_mz"].to_numpy(), rep_df["adduct"].to_numpy())
    in_pool = np.fromiter((key in pool.row_of for key in rep_df["inchikey14"]), dtype=bool, count=len(rep_df))
    keep = ~np.isnan(mass) & in_pool
    rows = rep_df.loc[keep]
    mass = mass[keep]
    order = np.argsort(mass, kind="stable")

    keys = rows["inchikey14"].to_numpy(dtype=object)[order]
    mzs, probs = [], []
    for mz, intensity, precursor in zip(
        rows["ms2_mzs"].to_numpy()[order],
        rows["ms2_normalized_intensities"].to_numpy()[order],
        rows["precursor_mz"].to_numpy()[order],
    ):
        clean_mz, clean_probs = similarity.clean_spectrum(
            mz,
            intensity,
            precursor_mz=precursor,
            intensity_floor=intensity_floor,
            max_peaks=max_peaks,
            intensity_power=intensity_power,
            entropy_weight=True,
        )
        mzs.append(clean_mz)
        probs.append(clean_probs)

    fingerprints = pool.fingerprints[[pool.row_of[key] for key in keys]] if len(keys) else np.empty((0, 256), np.uint8)
    return AnalogIndex(
        inchikey14=keys,
        neutral_mass=mass[order],
        store=fastsim.pack_spectra(mzs, probs),
        fingerprints=fingerprints,
    )


def molecule_analogs(
    index: AnalogIndex,
    spectra: list,
    target_mass: float,
    window_da: float = 200.0,
    n_analog: int = 100,
    tolerance: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Top `n_analog` representatives within ±`window_da` of `target_mass`,
    by max similarity over the molecule's cleaned `spectra`; each reference
    is also tried shifted by `target_mass - its mass`."""
    empty = (np.empty(0, dtype=np.int64), np.empty(0))
    if not spectra or np.isnan(target_mass):
        return empty
    lo = np.searchsorted(index.neutral_mass, target_mass - window_da, side="left")
    hi = np.searchsorted(index.neutral_mass, target_mass + window_da, side="right")
    idx = np.arange(lo, hi, dtype=np.int64)
    if len(idx) == 0:
        return empty
    shifts = target_mass - index.neutral_mass[idx]
    best = np.zeros(len(idx))
    for mz, probs in spectra:
        if len(mz):
            best = np.maximum(best, fastsim.score_many(mz, probs, index.store, idx, shifts, tolerance))
    top = np.argsort(-best, kind="stable")[:n_analog]
    top = top[best[top] > 0]
    return idx[top], best[top]
