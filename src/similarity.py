"""Spectral peak cleaning and similarity scoring.

Peak cleaning and the entropy-weighted similarity metric reproduce the
public top-1 CASMI 2026 forum solution's approach
(discussion/SOLUTIONS/0-339-top-1-4-channel-transformer-analog-ensemble.ipynb,
cell "Evidence Channels"), sourced against Li et al. 2021 (spectral entropy
similarity, RESOURCES.md "Papers"). `cosine_similarity` (Task 4) is the
plain-cosine alternative named in `data/dataset.txt`'s "Other resources"
section, used to answer spec Section 5's Channel 1 open question: does
entropy weighting actually beat plain cosine on our harness? Prototyped
against real data in notebooks/02_channel1_library_match.ipynb before
graduating here (structuring-ml-projects skill's graduation rule).
"""
import numpy as np

# matchms is imported lazily inside the cosine-only helpers below: the entropy
# path (the one Channel 1's gate chose) needs only numpy, and the Kaggle
# submission notebook runs offline where matchms may not be installed.


def clean_spectrum(
    mz: np.ndarray,
    intensities: np.ndarray,
    precursor_mz: float | None = None,
    intensity_floor: float = 0.002,
    max_peaks: int = 256,
    intensity_power: float = 1.0,
    entropy_weight: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Optional precursor filter, floor + top-K peak selection, then
    convert intensities to a probability distribution
    (`intensity ** intensity_power`, normalized).

    If `precursor_mz` is given (Channel 1 plan amendment 2026-09-21, point
    6), peaks with `mz > precursor_mz + 2` are dropped first — they cannot
    be real fragments (heavier than the intact precursor) and are isotope/
    multimer noise. `precursor_mz=None` (default) skips this step, matching
    the pre-amendment behavior used by the Task 3/4 pairwise comparisons.

    If `entropy_weight`, spectra whose raw spectral entropy is below 3.0
    nats (dominated by one or a few peaks) get their probabilities
    reweighted by `p ** (0.25 + 0.25 * entropy)` before renormalizing —
    pulls weight toward minor peaks for low-information spectra, matching
    the top-1 solution's `ENT_WEIGHT` behavior.

    Returns `(mz, probabilities)`, both sorted by ascending `mz`, with
    `probabilities.sum() == 1.0`. Returns two empty arrays if `mz` is
    empty, every intensity is non-positive, or the precursor filter drops
    every peak.
    """
    mz = np.asarray(mz, dtype=np.float64)
    intensities = np.asarray(intensities, dtype=np.float64)
    if len(mz) == 0:
        return np.empty(0), np.empty(0)

    if precursor_mz is not None and not np.isnan(precursor_mz):
        keep_precursor = mz <= precursor_mz + 2.0
        mz, intensities = mz[keep_precursor], intensities[keep_precursor]
        if len(mz) == 0:
            return np.empty(0), np.empty(0)

    max_intensity = intensities.max()
    if max_intensity <= 0:
        return np.empty(0), np.empty(0)

    keep = intensities >= intensity_floor * max_intensity
    mz, intensities = mz[keep], intensities[keep]

    if len(mz) > max_peaks:
        keep_idx = np.argsort(intensities)[-max_peaks:]
        mz, intensities = mz[keep_idx], intensities[keep_idx]

    order = np.argsort(mz)
    mz, intensities = mz[order], intensities[order]

    weighted = intensities**intensity_power
    total = weighted.sum()
    if total <= 0:
        return np.empty(0), np.empty(0)
    probs = weighted / total

    if entropy_weight:
        nonzero = probs > 0
        spectral_entropy = float(-(probs[nonzero] * np.log(probs[nonzero])).sum())
        if spectral_entropy < 3.0:
            w = 0.25 + 0.25 * spectral_entropy
            probs = probs**w
            probs = probs / probs.sum()

    return mz, probs


def _entropy(probs: np.ndarray) -> float:
    nonzero = probs > 0
    return float(-(probs[nonzero] * np.log(probs[nonzero])).sum())


def entropy_similarity(
    query_mz: np.ndarray,
    query_probs: np.ndarray,
    ref_mz: np.ndarray,
    ref_probs: np.ndarray,
    tolerance: float = 0.01,
) -> float:
    """Spectral-entropy similarity between two already-cleaned spectra
    (`clean_spectrum` output), matching the top-1 forum solution's
    `entropy_sim` and sourced against Li et al. 2021's entropy-similarity
    formula: merge peaks within `tolerance` Da (summing aligned
    intensities), then
    `1 - (2*S_merged - S_query - S_ref) / ln(4)`, where `S` is Shannon
    entropy of each (re-normalized) probability distribution. Returns 0.0
    if either spectrum has no peaks. Prototyped in
    notebooks/02_channel1_library_match.ipynb against a real cross-library
    same-structure pair before graduating here.
    """
    query_mz = np.asarray(query_mz, dtype=np.float64)
    query_probs = np.asarray(query_probs, dtype=np.float64)
    ref_mz = np.asarray(ref_mz, dtype=np.float64)
    ref_probs = np.asarray(ref_probs, dtype=np.float64)
    if len(query_mz) == 0 or len(ref_mz) == 0:
        return 0.0

    s_query = _entropy(query_probs)
    s_ref = _entropy(ref_probs)

    merged = []
    i = j = 0
    while i < len(query_mz) and j < len(ref_mz):
        diff = query_mz[i] - ref_mz[j]
        if diff < -tolerance:
            merged.append(query_probs[i]); i += 1
        elif diff > tolerance:
            merged.append(ref_probs[j]); j += 1
        else:
            merged.append(query_probs[i] + ref_probs[j]); i += 1; j += 1
    merged.extend(query_probs[i:])
    merged.extend(ref_probs[j:])

    merged_arr = np.asarray(merged, dtype=np.float64)
    total = merged_arr.sum()
    if total <= 0:
        return 0.0
    merged_probs = merged_arr / total
    s_merged = _entropy(merged_probs)

    return 1.0 - (2.0 * s_merged - s_query - s_ref) / np.log(4.0)


def build_spectrum(mz: np.ndarray, probs: np.ndarray) -> "Spectrum | None":
    """Build a `matchms.Spectrum` from an already-cleaned spectrum, or
    `None` if it has no peaks. Building a `Spectrum` has real overhead
    (matchms validation/metadata handling); this is split out from
    `cosine_similarity` so a caller that scores the SAME spectrum against
    many others (a reference-library row matched against many queries, or
    a query row matched against many candidates) can build it once and
    reuse it via `cosine_similarity_from_spectra`, instead of rebuilding it
    on every pairwise call.

    `metadata_harmonization=False`: these spectra carry no metadata at all
    (only peaks, which is all `CosineGreedy` reads), so matchms' metadata
    harmonization pass has nothing to harmonize -- it only costs time and
    emits one "No precursor_mz found in metadata" warning per spectrum,
    which at reference-library scale (hundreds of thousands of rows) is
    itself a measurable cost. Peak values, and therefore every score, are
    unaffected.
    """
    from matchms import Spectrum

    mz = np.asarray(mz, dtype=np.float64)
    if len(mz) == 0:
        return None
    return Spectrum(
        mz=mz,
        intensities=np.asarray(probs, dtype=np.float64),
        metadata={},
        metadata_harmonization=False,
    )


_COSINE_GREEDY_BY_TOLERANCE: dict = {}


def _cosine_greedy(tolerance: float) -> "CosineGreedy":
    """One `CosineGreedy` instance per tolerance, reused across calls.

    **Performance note (2026-09-22):** `CosineGreedy(...)` was previously
    constructed inside every pairwise call. Measured on real cleaned train
    spectra, that made one `cosine_similarity_from_spectra` call cost
    ~1,084 us against ~28 us when the instance is reused -- a 38x
    difference, and the dominant cost of Channel 1's entire cosine arm
    (~22.8M pairwise scorings at full cohort scale: ~6.9 hours vs ~11
    minutes). The instance is stateless between `pair` calls, so reuse is
    safe; keying by tolerance keeps callers that pass different tolerances
    correct.
    """
    greedy = _COSINE_GREEDY_BY_TOLERANCE.get(tolerance)
    if greedy is None:
        from matchms.similarity import CosineGreedy

        greedy = CosineGreedy(tolerance=tolerance)
        _COSINE_GREEDY_BY_TOLERANCE[tolerance] = greedy
    return greedy


def cosine_similarity_from_spectra(
    query_spectrum: "Spectrum | None",
    ref_spectrum: "Spectrum | None",
    tolerance: float = 0.01,
) -> float:
    """Same metric as `cosine_similarity`, but takes already-built
    `matchms.Spectrum` objects (from `build_spectrum`) instead of raw
    arrays, skipping the (non-trivial) construction cost on every call.
    Returns 0.0 if either spectrum is `None` (no peaks)."""
    if query_spectrum is None or ref_spectrum is None:
        return 0.0
    result = _cosine_greedy(tolerance).pair(ref_spectrum, query_spectrum)
    return float(result["score"])


def cosine_similarity(
    query_mz: np.ndarray,
    query_probs: np.ndarray,
    ref_mz: np.ndarray,
    ref_probs: np.ndarray,
    tolerance: float = 0.01,
) -> float:
    """Plain cosine similarity between two already-cleaned spectra, via
    `matchms.similarity.CosineGreedy` — the plain-cosine baseline named in
    `data/dataset.txt`'s "Other resources" section, used to answer spec
    Section 5's Channel 1 open question against `entropy_similarity`.
    Returns 0.0 if either spectrum has no peaks. Prototyped in
    notebooks/02_channel1_library_match.ipynb before graduating here.

    Builds a fresh `Spectrum` for each argument on every call -- callers
    that score the same spectrum repeatedly (a reference row against many
    queries, or vice versa) should use `build_spectrum` once per row and
    `cosine_similarity_from_spectra` instead.
    """
    return cosine_similarity_from_spectra(
        build_spectrum(query_mz, query_probs), build_spectrum(ref_mz, ref_probs), tolerance
    )
