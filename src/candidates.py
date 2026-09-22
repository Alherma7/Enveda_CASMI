"""Reference-spectra library index for Channel 1 (library match, spec Section 5).

Prototyped against real data in notebooks/02_channel1_library_match.ipynb
before graduating here (structuring-ml-projects skill's graduation rule).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import features, similarity


@dataclass
class ReferenceLibrary:
    """A cleaned, neutral-mass-sorted reference library for ppm-window candidate lookup."""

    inchikey14: np.ndarray
    neutral_mass: np.ndarray
    cleaned_mz: list
    cleaned_probs: list
    cleaned_spectra: list | None = None
    """One `matchms.Spectrum` (or `None` for an empty spectrum) per row,
    built once here instead of on every pairwise `cosine_similarity` call
    a reference row is scored in -- a row can be re-scored against many
    different queries over a run. Only populated when `build_reference_library`
    is called with `entropy_weight=False` (`entropy_similarity` doesn't use
    matchms, so building these for the entropy-weighted library would be
    pure waste)."""


def build_reference_library(
    library_df: pd.DataFrame,
    entropy_weight: bool = True,
    intensity_floor: float = 0.002,
    max_peaks: int = 256,
    intensity_power: float = 1.0,
) -> ReferenceLibrary:
    """Clean every spectrum in `library_df` once (`similarity.clean_spectrum`,
    passing each row's own `precursor_mz` per the Channel 1 plan amendment's
    point 6 — train spectra get the precursor+2 Da peak strip) and index it
    by ascending neutral mass (`features.neutral_mass`) for
    `candidates_within_ppm`. Rows whose adduct is outside `config.ADDUCTS`
    (the ten test-set adducts) are dropped — see
    `src/features.py::neutral_mass`'s coverage note.

    When `entropy_weight=False`, also builds each row's `matchms.Spectrum`
    once (`cleaned_spectra`), so `channel1.predict_channel1`'s cosine arm
    never has to rebuild it per query match.
    """
    neutral_mass = features.neutral_mass(
        library_df["precursor_mz"].to_numpy(), library_df["adduct"].to_numpy()
    )
    valid = ~np.isnan(neutral_mass)
    library_df = library_df.loc[valid].reset_index(drop=True)
    neutral_mass = neutral_mass[valid]

    order = np.argsort(neutral_mass)
    neutral_mass = neutral_mass[order]
    inchikey14 = library_df["inchikey14"].to_numpy()[order]
    precursor_mz = library_df["precursor_mz"].to_numpy()[order]
    mzs = library_df["ms2_mzs"].to_numpy()[order]
    intensities = library_df["ms2_normalized_intensities"].to_numpy()[order]

    cleaned_mz, cleaned_probs = [], []
    cleaned_spectra = [] if not entropy_weight else None
    for mz, intensity, pmz in zip(mzs, intensities, precursor_mz):
        clean_mz, clean_probs = similarity.clean_spectrum(
            mz,
            intensity,
            precursor_mz=pmz,
            intensity_floor=intensity_floor,
            max_peaks=max_peaks,
            intensity_power=intensity_power,
            entropy_weight=entropy_weight,
        )
        cleaned_mz.append(clean_mz)
        cleaned_probs.append(clean_probs)
        if cleaned_spectra is not None:
            cleaned_spectra.append(similarity.build_spectrum(clean_mz, clean_probs))

    return ReferenceLibrary(
        inchikey14=inchikey14,
        neutral_mass=neutral_mass,
        cleaned_mz=cleaned_mz,
        cleaned_probs=cleaned_probs,
        cleaned_spectra=cleaned_spectra,
    )


def candidates_within_ppm(
    library: ReferenceLibrary, target_mass: float, ppm_window: float
) -> np.ndarray:
    """Indices into `library` whose `neutral_mass` is within `ppm_window`
    ppm of `target_mass` (top-1 solution's `PPM_WIN`, default 8.5)."""
    tol = target_mass * ppm_window / 1e6
    lo = np.searchsorted(library.neutral_mass, target_mass - tol, side="left")
    hi = np.searchsorted(library.neutral_mass, target_mass + tol, side="right")
    return np.arange(lo, hi)
