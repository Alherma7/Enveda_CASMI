"""Channel 1: direct library match via spectral similarity (spec Section 5).

Prototyped against real data in notebooks/02_channel1_library_match.ipynb
before graduating here (structuring-ml-projects skill's graduation rule).
"""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config, features, similarity
from src.candidates import ReferenceLibrary, candidates_within_ppm


@dataclass
class LibraryDetail:
    """Per-spectrum Channel 1 evidence of one molecule (gate-free ranker spec, 3.1)."""

    n_spectra: int
    """Query rows of the molecule, including rows Channel 1 skips (NaN mass, empty spectrum)."""
    per_spectrum: dict
    """inchikey14 -> (n_spectra,) best entropy score of each query row; 0 = no hit from that row."""
    same_adduct: dict
    """inchikey14 -> best score over hits whose reference adduct equals the query row's adduct (0 if none)."""


def predict_channel1_detail(query_df: pd.DataFrame, library: ReferenceLibrary, ppm_window: float = 8.5,
                            intensity_floor: float = 0.002, max_peaks: int = 256, intensity_power: float = 1.0,
                            mz_tolerance: float = 0.01) -> dict:
    """Entropy arm of `predict_channel1`, keeping each query row's score. Only molecules with at least
    one hit are returned. Keys are inserted in first-encounter order, like `predict_channel1`."""
    query_neutral_mass = features.neutral_mass(query_df["precursor_mz"].to_numpy(), query_df["adduct"].to_numpy())
    molecule_ids = query_df["molecule_id"].to_numpy()
    position = query_df.groupby("molecule_id", sort=False).cumcount().to_numpy()
    n_rows = query_df.groupby("molecule_id", sort=False).size().to_dict()
    details: dict = {}
    for row_idx, (_, row) in enumerate(query_df.iterrows()):
        target_mass = query_neutral_mass[row_idx]
        if np.isnan(target_mass):
            continue
        query_mz, query_probs = similarity.clean_spectrum(
            row["ms2_mzs"], row["ms2_normalized_intensities"], precursor_mz=row["precursor_mz"],
            intensity_floor=intensity_floor, max_peaks=max_peaks, intensity_power=intensity_power, entropy_weight=True)
        if len(query_mz) == 0:
            continue
        molecule_id = molecule_ids[row_idx]
        pos = position[row_idx]
        for i in candidates_within_ppm(library, target_mass, ppm_window):
            ref_mz, ref_probs = library.cleaned_mz[i], library.cleaned_probs[i]
            if len(ref_mz) == 0:
                continue
            score = similarity.entropy_similarity(query_mz, query_probs, ref_mz, ref_probs, mz_tolerance)
            detail = details.get(molecule_id)
            if detail is None:
                detail = details[molecule_id] = LibraryDetail(int(n_rows[molecule_id]), {}, {})
            key = library.inchikey14[i]
            scores = detail.per_spectrum.get(key)
            if scores is None:
                scores = detail.per_spectrum[key] = np.zeros(detail.n_spectra)
                detail.same_adduct[key] = 0.0
            if score > scores[pos]:
                scores[pos] = score
            if library.adduct is not None and library.adduct[i] == row["adduct"] and score > detail.same_adduct[key]:
                detail.same_adduct[key] = score
    return details


def detail_to_predictions(details: dict) -> dict:
    """`predict_channel1`'s output (max per key, sorted by descending score) from the per-spectrum detail."""
    return {mid: sorted(((key, float(s.max())) for key, s in d.per_spectrum.items()), key=lambda item: -item[1])
            for mid, d in details.items()}


def predict_channel1(
    query_df: pd.DataFrame,
    library: ReferenceLibrary,
    ppm_window: float = 8.5,
    entropy_weight: bool = True,
    intensity_floor: float = 0.002,
    max_peaks: int = 256,
    intensity_power: float = 1.0,
    mz_tolerance: float = 0.01,
) -> dict[str, list[tuple[str, float]]]:
    """For each `molecule_id` in `query_df`, score every library candidate
    within `ppm_window` ppm of any of its spectra's neutral mass, keeping
    the MAX similarity per candidate `inchikey14` across all of the
    molecule's spectra (mirrors the top-1 solution's `lib_sim`). Returns
    `molecule_id -> [(inchikey14, score), ...]` sorted by descending score.

    **Design note:** groups by whatever is in `query_df`'s `molecule_id`
    column — for a real submission that is the competition's own
    `molecule_id`, but for the tier-simulation harness the caller
    deliberately sets `query_df["molecule_id"] = query_df["inchikey14"]`
    so held-out spectra aggregate by structure, matching how
    `split_by_inchikey14` groups folds.

    Each query spectrum is cleaned with its own row's `precursor_mz`
    (Channel 1 plan amendment point 6 — query spectra are train data too).
    Rows whose adduct is outside `config.ADDUCTS`, or whose spectrum is
    empty after `similarity.clean_spectrum`, contribute no evidence and
    are silently skipped.
    """
    if entropy_weight:
        return detail_to_predictions(predict_channel1_detail(
            query_df, library, ppm_window, intensity_floor, max_peaks, intensity_power, mz_tolerance))
    query_neutral_mass = features.neutral_mass(
        query_df["precursor_mz"].to_numpy(), query_df["adduct"].to_numpy()
    )
    best_score: dict[str, dict[str, float]] = defaultdict(dict)

    for row_idx, (_, row) in enumerate(query_df.iterrows()):
        target_mass = query_neutral_mass[row_idx]
        if np.isnan(target_mass):
            continue
        molecule_id = row["molecule_id"]
        query_mz, query_probs = similarity.clean_spectrum(
            row["ms2_mzs"],
            row["ms2_normalized_intensities"],
            precursor_mz=row["precursor_mz"],
            intensity_floor=intensity_floor,
            max_peaks=max_peaks,
            intensity_power=intensity_power,
            entropy_weight=entropy_weight,
        )
        if len(query_mz) == 0:
            continue
        # Built once per query row (not once per candidate below) -- matchms Spectrum
        # construction has real overhead, and a query row can match many candidates.
        query_spectrum = similarity.build_spectrum(query_mz, query_probs) if not entropy_weight else None

        cand_idx = candidates_within_ppm(library, target_mass, ppm_window)
        for i in cand_idx:
            if entropy_weight:
                ref_mz, ref_probs = library.cleaned_mz[i], library.cleaned_probs[i]
                if len(ref_mz) == 0:
                    continue
                score = similarity.entropy_similarity(query_mz, query_probs, ref_mz, ref_probs, mz_tolerance)
            else:
                # Prefer the library's precomputed Spectrum (built once in
                # build_reference_library, reused across every query that matches this
                # row) -- fall back to building it here only if the caller passed a
                # library that wasn't built with entropy_weight=False.
                ref_spectrum = (
                    library.cleaned_spectra[i]
                    if library.cleaned_spectra is not None
                    else similarity.build_spectrum(library.cleaned_mz[i], library.cleaned_probs[i])
                )
                score = similarity.cosine_similarity_from_spectra(query_spectrum, ref_spectrum, mz_tolerance)
            key = library.inchikey14[i]
            if score > best_score[molecule_id].get(key, -1.0):
                best_score[molecule_id][key] = score

    return {
        molecule_id: sorted(scores.items(), key=lambda item: -item[1])
        for molecule_id, scores in best_score.items()
    }


def inchikey14_to_smiles(train_df: pd.DataFrame) -> dict[str, str]:
    """One representative `normalized_smiles` per `inchikey14` (first
    occurrence). Exact choice among duplicates doesn't matter for scoring:
    `evaluate.mrr_at_25` matches by re-derived InChIKey14, not by string
    equality, so any valid SMILES reducing to that InChIKey14 is
    equivalent."""
    return (
        train_df.drop_duplicates("inchikey14")
        .set_index("inchikey14")["normalized_smiles"]
        .to_dict()
    )


def to_submission_format(
    ranked_predictions: dict[str, list[tuple[str, float]]],
    smiles_lookup: dict[str, str],
    topn: int = config.TOPN,
) -> dict[str, list[str]]:
    """Convert `predict_channel1`'s `inchikey14`-ranked output into the
    `molecule_id -> [smiles, ...]` shape `evaluate.mrr_at_25` expects.
    Candidates with no entry in `smiles_lookup` are dropped rather than
    raising."""
    submission = {}
    for molecule_id, ranked in ranked_predictions.items():
        smiles_list = [
            smiles_lookup[inchikey14]
            for inchikey14, _score in ranked[:topn]
            if inchikey14 in smiles_lookup
        ]
        submission[molecule_id] = smiles_list
    return submission
