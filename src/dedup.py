"""Metric-free near-duplicate detection for cross-library spectrum pairs.

Channel 1 plan amendment 2026-09-21, point 3: two spectra of the same
molecule and adduct from different libraries can be the same underlying
measurement re-uploaded by a different curator, which would inflate
tier1_sim recall with a trivial "find literally the same data twice" match
and bias the entropy-vs-cosine comparison toward whichever metric happens
to score raw-duplicate pairs higher. The rule here is independent of any
similarity metric, so it can be used to correct a Channel 1 evaluation
without circularity.

Graduated from `notebooks/01_eda.ipynb` section 11.1 (`es_duplicado`),
where it was built and validated against 4,826 real same-molecule,
same-adduct, cross-library pairs: the corrected thresholds (0.02 intensity
tolerance, 10% extra-long-spectrum budget) were fixed without looking at
cosine similarity, which was used only afterward to check the rule (73.5%
overlap between the rule and cosine>=0.99 on comparable-energy pairs; the
rule is conservative, missing 122 of 807 cosine>=0.99 pairs).
"""
import numpy as np
import pandas as pd

from src import similarity

MIN_PEAKS = 7
MZ_ROUND_TOL = 6e-4
INTENSITY_TOL = 2e-3
SUBSET_MZ_TOL = 2e-3
MIN_MATCHED_FRACTION = 0.99
SUBSET_INTENSITY_TOL = 0.02
MAX_EXTRA_LONG_INTENSITY = 0.10
MAX_COLLISION_ENERGY_DIFF_EV = 10.0


def is_near_duplicate(
    mz1: np.ndarray,
    intensities1: np.ndarray,
    mz2: np.ndarray,
    intensities2: np.ndarray,
) -> bool | None:
    """Whether two raw (uncleaned) spectra are the same underlying
    measurement, re-uploaded with possibly different rounding or noise
    trimming. Returns `None` (inconclusive) if the shorter spectrum has
    fewer than `MIN_PEAKS` peaks.

    A pair counts as a near-duplicate if either:
    (a) same peak count, m/z equal within `MZ_ROUND_TOL` Da and
        intensities within `INTENSITY_TOL` (a rounding-only re-upload); or
    (b) every peak of the shorter spectrum is present in the longer one
        (within `SUBSET_MZ_TOL` Da, covering >= `MIN_MATCHED_FRACTION` of
        the shorter spectrum's total intensity), their matched
        intensities agree within `SUBSET_INTENSITY_TOL`, and the longer
        spectrum's peaks outside that match carry no more than
        `MAX_EXTRA_LONG_INTENSITY` of its own total intensity (the same
        spectrum with noise trimmed differently).

    Does not check the collision-energy gate — callers compare energies
    separately (see `collision_energy_is_comparable`) since MGF/train
    representations of "unknown energy" differ.
    """
    mz1 = np.asarray(mz1, dtype=np.float64)
    intensities1 = np.asarray(intensities1, dtype=np.float64)
    mz2 = np.asarray(mz2, dtype=np.float64)
    intensities2 = np.asarray(intensities2, dtype=np.float64)

    if len(mz1) > len(mz2):
        mz1, intensities1, mz2, intensities2 = mz2, intensities2, mz1, intensities1
    n1, n2 = len(mz1), len(mz2)
    if n1 < MIN_PEAKS:
        return None

    order1, order2 = np.argsort(mz1), np.argsort(mz2)
    mz1, intensities1 = mz1[order1], intensities1[order1]
    mz2, intensities2 = mz2[order2], intensities2[order2]

    if (
        n1 == n2
        and np.all(np.abs(mz1 - mz2) <= MZ_ROUND_TOL)
        and np.all(np.abs(intensities1 - intensities2) <= INTENSITY_TOL)
    ):
        return True

    nearest = np.clip(np.searchsorted(mz2, mz1), 1, n2 - 1)
    nearest = np.where(
        np.abs(mz2[nearest] - mz1) <= np.abs(mz2[nearest - 1] - mz1), nearest, nearest - 1
    )
    matched = np.abs(mz2[nearest] - mz1) <= SUBSET_MZ_TOL

    if (
        n1 < n2
        and intensities1.sum() > 0
        and intensities1[matched].sum() / intensities1.sum() >= MIN_MATCHED_FRACTION
    ):
        max_intensity_diff = np.abs(intensities1[matched] - intensities2[nearest[matched]]).max()
        extra_long_fraction = 1 - intensities2[np.unique(nearest[matched])].sum() / intensities2.sum()
        if max_intensity_diff <= SUBSET_INTENSITY_TOL and extra_long_fraction <= MAX_EXTRA_LONG_INTENSITY:
            return True

    return False


def collision_energy_is_comparable(ce1: float | None, ce2: float | None) -> bool:
    """Two collision energies are comparable if both are unknown (NaN/None)
    or their difference is at most `MAX_COLLISION_ENERGY_DIFF_EV`."""
    ce1_known = ce1 is not None and not np.isnan(ce1)
    ce2_known = ce2 is not None and not np.isnan(ce2)
    if not ce1_known and not ce2_known:
        return True
    if ce1_known != ce2_known:
        return False
    return abs(ce1 - ce2) <= MAX_COLLISION_ENERGY_DIFF_EV


def _scalar_collision_energy(collision_energy_ev) -> float | None:
    """Reduce a possibly multi-value `collision_energy_ev` cell (some rows
    are a merged/stacked-energy spectrum) to one comparable number via its
    mean. `None`/empty stays `None` ("unknown")."""
    if collision_energy_ev is None:
        return None
    arr = np.atleast_1d(collision_energy_ev).astype(np.float64)
    arr = arr[~np.isnan(arr)]
    return float(arr.mean()) if len(arr) else None


def find_tier1_reference_overlap(
    train_df: pd.DataFrame,
    tiers: dict[str, str],
    library_mask: pd.Series,
    query_rows: pd.Index,
) -> pd.DataFrame:
    """For every tier1_sim molecule in `tiers`, check its reserved reference
    row(s) (`library_mask`) against its own query row(s) (`query_rows`),
    restricted to comparable-energy pairs (`collision_energy_is_comparable`).

    Answers the Channel 1 plan amendment's point 3: "report how much tier 1
    of the cohort drops, with the rule (lower bound) and with cosine >= 0.99
    (sensitivity)" -- so both checks are computed together here, one pass
    over the same pairs.

    Returns a DataFrame indexed by `inchikey14` (only tier1_sim molecules)
    with columns:
    - `rule_duplicate`: True if any comparable-energy pair is a near-duplicate
      by `is_near_duplicate`.
    - `max_cosine`: the highest plain-cosine similarity among comparable-
      energy pairs (NaN if no comparable-energy pair exists at all -- that
      molecule cannot be checked by either criterion).
    """
    query_df = train_df.loc[query_rows]
    library_df = train_df.loc[library_mask]

    rows = []
    for inchikey14, tier in tiers.items():
        if tier != "tier1_sim":
            continue
        q_rows = query_df.loc[query_df["inchikey14"] == inchikey14]
        r_rows = library_df.loc[library_df["inchikey14"] == inchikey14]

        rule_duplicate = False
        max_cosine = np.nan
        for _, q in q_rows.iterrows():
            ce_q = _scalar_collision_energy(q["collision_energy_ev"])
            q_clean = similarity.clean_spectrum(
                q["ms2_mzs"], q["ms2_normalized_intensities"], entropy_weight=False
            )
            for _, r in r_rows.iterrows():
                ce_r = _scalar_collision_energy(r["collision_energy_ev"])
                if not collision_energy_is_comparable(ce_q, ce_r):
                    continue
                verdict = is_near_duplicate(
                    q["ms2_mzs"], q["ms2_normalized_intensities"],
                    r["ms2_mzs"], r["ms2_normalized_intensities"],
                )
                if verdict:
                    rule_duplicate = True
                r_clean = similarity.clean_spectrum(
                    r["ms2_mzs"], r["ms2_normalized_intensities"], entropy_weight=False
                )
                cosine = similarity.cosine_similarity(*q_clean, *r_clean)
                if np.isnan(max_cosine) or cosine > max_cosine:
                    max_cosine = cosine

        rows.append({"inchikey14": inchikey14, "rule_duplicate": rule_duplicate, "max_cosine": max_cosine})

    return pd.DataFrame(rows).set_index("inchikey14")
