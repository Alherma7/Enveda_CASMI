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

from src import config, similarity

MIN_PEAKS = 7
MZ_ROUND_TOL = 6e-4
INTENSITY_TOL = 2e-3
SUBSET_MZ_TOL = 2e-3
MIN_MATCHED_FRACTION = 0.99
SUBSET_INTENSITY_TOL = 0.02
MAX_EXTRA_LONG_INTENSITY = 0.10
MAX_COLLISION_ENERGY_DIFF_EV = 10.0
SENSITIVITY_COSINE_THRESHOLD = 0.99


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
    max_rows_per_side: int = 100,
    random_state: int = config.RANDOM_STATE,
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

    **Performance note:** a handful of real train structures have hundreds to
    over a thousand spectra in a single library (a "hub" molecule measured
    repeatedly), which makes the naive per-pair comparison for that one
    molecule alone O(query_rows * reference_rows). To stay fast at real
    scale this groups `query_df`/`library_df` by `inchikey14` ONCE up front
    (never re-filtering the full frame per molecule), cleans each row's
    spectrum ONCE (never recomputed per pair), and stops comparing a
    molecule's pairs as soon as both `rule_duplicate` is True and
    `max_cosine` has reached `SENSITIVITY_COSINE_THRESHOLD` (0.99) -- both
    thresholds are already resolved, so further pairs cannot change either
    reported value. Also skips the (redundant) `is_near_duplicate` call
    once `rule_duplicate` is already True, and the `cosine_similarity` call
    (the expensive one -- builds two matchms `Spectrum` objects) once
    `max_cosine` has already cleared the threshold.

    A handful of real structures have 100-1000+ spectra in one library (a
    "hub" molecule); if the early-exit above never fires for one (e.g. no
    comparable-energy pair happens to be a duplicate), the full cross
    product is still expensive. `max_rows_per_side` bounds the worst case:
    a molecule's query or reference rows beyond this count are randomly
    subsampled (seeded by `random_state`) down to it before comparing --
    duplicate spectra are typically pervasive within a hub (bulk re-uploads
    of the same measurement), so a subsample reliably detects them without
    the full O(query_rows * reference_rows) cost.
    """
    rng = np.random.default_rng(random_state)
    query_groups = train_df.loc[query_rows].groupby("inchikey14").groups
    library_groups = train_df.loc[library_mask].groupby("inchikey14").groups

    def _capped(idx):
        if len(idx) <= max_rows_per_side:
            return idx
        return rng.choice(np.asarray(idx), size=max_rows_per_side, replace=False)

    rows = []
    for inchikey14, tier in tiers.items():
        if tier != "tier1_sim":
            continue
        q_idx = query_groups.get(inchikey14)
        r_idx = library_groups.get(inchikey14)
        if q_idx is None or r_idx is None:
            rows.append({"inchikey14": inchikey14, "rule_duplicate": False, "max_cosine": np.nan})
            continue
        q_rows = train_df.loc[_capped(q_idx)]
        r_rows = train_df.loc[_capped(r_idx)]

        q_cleaned = [
            (
                _scalar_collision_energy(row["collision_energy_ev"]),
                similarity.clean_spectrum(row["ms2_mzs"], row["ms2_normalized_intensities"], entropy_weight=False),
                row["ms2_mzs"], row["ms2_normalized_intensities"],
            )
            for _, row in q_rows.iterrows()
        ]
        r_cleaned = [
            (
                _scalar_collision_energy(row["collision_energy_ev"]),
                similarity.clean_spectrum(row["ms2_mzs"], row["ms2_normalized_intensities"], entropy_weight=False),
                row["ms2_mzs"], row["ms2_normalized_intensities"],
            )
            for _, row in r_rows.iterrows()
        ]

        rule_duplicate = False
        max_cosine = np.nan
        for ce_q, q_clean, q_mz, q_int in q_cleaned:
            if rule_duplicate and not np.isnan(max_cosine) and max_cosine >= SENSITIVITY_COSINE_THRESHOLD:
                break
            for ce_r, r_clean, r_mz, r_int in r_cleaned:
                if not collision_energy_is_comparable(ce_q, ce_r):
                    continue
                # Both checks are reported as independent thresholds (the rule, and
                # cosine>=0.99 as a sensitivity check) -- skip whichever one this
                # molecule has already resolved, since further pairs cannot change it.
                if not rule_duplicate and is_near_duplicate(q_mz, q_int, r_mz, r_int):
                    rule_duplicate = True
                if np.isnan(max_cosine) or max_cosine < SENSITIVITY_COSINE_THRESHOLD:
                    cosine = similarity.cosine_similarity(*q_clean, *r_clean)
                    if np.isnan(max_cosine) or cosine > max_cosine:
                        max_cosine = cosine
                if rule_duplicate and not np.isnan(max_cosine) and max_cosine >= SENSITIVITY_COSINE_THRESHOLD:
                    break

        rows.append({"inchikey14": inchikey14, "rule_duplicate": rule_duplicate, "max_cosine": max_cosine})

    return pd.DataFrame(rows).set_index("inchikey14")
