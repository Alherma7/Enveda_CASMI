"""Per-candidate isomer evidence for the evidence ranker (spec 2026-09-30, Section 3.2). Pure function shared by the
dataset builder and the submission (through channel2.candidate_arrays)."""
import numpy as np

from src import channel2, fragments
from src import pool as pool_mod

EVIDENCE_FEATURES = ("frag_score", "frag_rank", "frag_gap_to_max", "frag_z", "frag_n_peaks",
                     "fp_single", "fp_single_rank", "fp_merged", "fp_merged_rank", "fp_cos",
                     "analog_rank", "analog_z")


def _rank(x: np.ndarray) -> np.ndarray:
    """1 = best (largest); ties share the best rank."""
    order = np.argsort(-x, kind="stable")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(1, len(x) + 1)
    for value in np.unique(x):
        same = x == value
        ranks[same] = ranks[same].min()
    return ranks


def evidence_columns(smiles, spectra, fp_bits_packed, z, z_views, analog) -> dict:
    n = len(smiles)
    frag = np.zeros(n)
    peaks = np.zeros(n)
    for i, smi in enumerate(smiles):
        masses, cuts = fragments.cached_fragment_masses(str(smi))
        frag[i], peaks[i] = fragments.explained(masses, cuts, spectra)
    out = {"frag_score": frag, "frag_rank": _rank(frag), "frag_gap_to_max": frag.max(initial=0.0) - frag,
           "frag_z": channel2.standardize(frag), "frag_n_peaks": peaks}
    for view in ("single", "merged"):
        zv = None if z_views is None else z_views.get(view)
        if zv is None or fp_bits_packed is None:
            out[f"fp_{view}"], out[f"fp_{view}_rank"] = np.zeros(n), np.full(n, float(n))
        else:
            s = pool_mod.fp_dot(fp_bits_packed, zv).astype(np.float64)
            out[f"fp_{view}"], out[f"fp_{view}_rank"] = s, _rank(s)
    if z is None or fp_bits_packed is None:
        out["fp_cos"] = np.zeros(n)
    else:
        bits = np.unpackbits(np.asarray(fp_bits_packed), axis=1, count=len(z)).astype(np.float64)
        p = 1.0 / (1.0 + np.exp(-np.asarray(z, np.float64)))
        norm = np.linalg.norm(bits, axis=1) * np.linalg.norm(p)
        out["fp_cos"] = np.divide(bits @ p, norm, out=np.zeros(n), where=norm > 0)
    analog = np.asarray(analog, np.float64)
    out["analog_rank"], out["analog_z"] = _rank(analog), channel2.standardize(analog)
    return out
