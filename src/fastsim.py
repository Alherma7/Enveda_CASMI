"""Entropy similarity compiled with numba, over flat peak arrays.

Same formula as `similarity.entropy_similarity` (Li et al. 2021; top-1
public solution's `entropy_sim` / `entropy_sim_shift`), rewritten so
Channel 2 can score one query spectrum against ~100k analog
representatives per call (Channel 2 spec, Section 3.3). The merged-spectrum
entropy is computed in one pass: with merged values m and T = sum(m),
S = -sum(m log m) / T + log T, which equals the reference implementation's
normalize-then-entropy. `tests/test_fastsim.py` pins equality with
`similarity.entropy_similarity` to 1e-9.
"""
import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

SHIFT_EPSILON = 0.001
"""Shifts smaller than this (Da) are treated as no shift (top-1's rule)."""


@dataclass
class PeakStore:
    """Many cleaned spectra in CSR form: spectrum i is
    `mz[offsets[i]:offsets[i + 1]]` / `probs[offsets[i]:offsets[i + 1]]`."""

    offsets: np.ndarray
    mz: np.ndarray
    probs: np.ndarray

    def __len__(self) -> int:
        return len(self.offsets) - 1


def pack_spectra(mzs: list, probs: list) -> PeakStore:
    """Concatenate already-cleaned spectra (`similarity.clean_spectrum`
    output, m/z ascending) into a `PeakStore`. Empty spectra are kept as
    zero-length rows so indices stay aligned with the caller's rows."""
    lengths = np.fromiter((len(m) for m in mzs), dtype=np.int64, count=len(mzs))
    offsets = np.zeros(len(mzs) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    flat_mz = np.empty(offsets[-1], dtype=np.float64)
    flat_probs = np.empty(offsets[-1], dtype=np.float64)
    for i, (mz, p) in enumerate(zip(mzs, probs)):
        flat_mz[offsets[i] : offsets[i + 1]] = mz
        flat_probs[offsets[i] : offsets[i + 1]] = p
    return PeakStore(offsets=offsets, mz=flat_mz, probs=flat_probs)


@njit(cache=True)
def _entropy(p):
    s = 0.0
    for x in p:
        if x > 0.0:
            s -= x * math.log(x)
    return s


@njit(cache=True)
def _xlogx(x):
    if x > 0.0:
        return x * math.log(x)
    return 0.0


@njit(cache=True)
def entropy_similarity_nb(qmz, qp, rmz, rp, tolerance, shift):
    """`similarity.entropy_similarity(qmz, qp, rmz + shift, rp, tolerance)`."""
    nq = len(qmz)
    nr = len(rmz)
    if nq == 0 or nr == 0:
        return 0.0
    s_query = _entropy(qp)
    s_ref = _entropy(rp)
    total = 0.0
    sum_xlogx = 0.0
    i = 0
    j = 0
    while i < nq and j < nr:
        diff = qmz[i] - (rmz[j] + shift)
        if diff < -tolerance:
            value = qp[i]
            i += 1
        elif diff > tolerance:
            value = rp[j]
            j += 1
        else:
            value = qp[i] + rp[j]
            i += 1
            j += 1
        total += value
        sum_xlogx += _xlogx(value)
    while i < nq:
        total += qp[i]
        sum_xlogx += _xlogx(qp[i])
        i += 1
    while j < nr:
        total += rp[j]
        sum_xlogx += _xlogx(rp[j])
        j += 1
    if total <= 0.0:
        return 0.0
    s_merged = -sum_xlogx / total + math.log(total)
    return 1.0 - (2.0 * s_merged - s_query - s_ref) / math.log(4.0)


@njit(cache=True, parallel=True)
def _score_batch(qmz, qp, offsets, mz, probs, idx, shifts, tolerance):
    out = np.zeros(len(idx))
    for k in prange(len(idx)):
        c = idx[k]
        a = offsets[c]
        b = offsets[c + 1]
        if b <= a:
            continue
        score = entropy_similarity_nb(qmz, qp, mz[a:b], probs[a:b], tolerance, 0.0)
        shift = shifts[k]
        if shift >= SHIFT_EPSILON or shift <= -SHIFT_EPSILON:
            shifted = entropy_similarity_nb(qmz, qp, mz[a:b], probs[a:b], tolerance, shift)
            if shifted > score:
                score = shifted
        out[k] = score
    return out


def score_many(query_mz, query_probs, store: PeakStore, idx, shifts=None, tolerance: float = 0.01) -> np.ndarray:
    """Similarity of one cleaned query spectrum against `store` rows `idx`:
    max(plain, shifted) per row, where row k's reference peaks are moved by
    `shifts[k]` Da (the top-1 solution's mass-shifted analog match). Empty
    query or empty `idx` gives zeros."""
    idx = np.asarray(idx, dtype=np.int64)
    query_mz = np.asarray(query_mz, dtype=np.float64)
    if len(query_mz) == 0 or len(idx) == 0:
        return np.zeros(len(idx))
    shifts = np.zeros(len(idx)) if shifts is None else np.asarray(shifts, dtype=np.float64)
    return _score_batch(
        query_mz,
        np.asarray(query_probs, dtype=np.float64),
        store.offsets,
        store.mz,
        store.probs,
        idx,
        shifts,
        float(tolerance),
    )
