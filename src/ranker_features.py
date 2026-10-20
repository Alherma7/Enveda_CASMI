"""Candidate features for the trained ranker (sub-project C spec, Section 4.1). One pure
function, used identically by the offline dataset builder and by the submission, so the model
never sees a feature computed two different ways. No "is a train structure" / "is in a curated
database" flag on purpose: a leak in our harness, and a membership prior that won locally and
lost on the LB for the 3rd-place team (RESOURCES.md, forum notes)."""
import dataclasses

import numpy as np
import pandas as pd

from src import channel2

FEATURES = (
    "lib", "mass_error_ppm",
    "analog_score", "best_analog_tanimoto", "sim_of_best_tanimoto_analog",
    "fp_raw", "fp_z", "fp_rank",
    "fp_gap_to_max", "analog_gap_to_max",
    "formula_score",
    "n_candidates", "n_spectra", "target_mass", "max_analog_sim", "max_lib",
)
EVIDENCE_FEATURES = ("frag_score", "frag_rank", "frag_gap_to_max", "frag_z", "frag_n_peaks",
                     "fp_single", "fp_single_rank", "fp_merged", "fp_merged_rank", "fp_cos",
                     "analog_rank", "analog_z")
"""Evidence ranker (spec 2026-09-30): appended after FEATURES when `arrays.evidence` is set. Defined here, not in
`src.evidence`, so loading a ranker never needs RDKit."""
LIBAGG_FEATURES = ("lib_mean", "lib_top3", "lib_nspec", "lib_same_adduct", "lib_rank", "lib_gap",
                   "lib_x_fz", "agree_lib", "agree_analog", "tan_zero_shift")
"""Gate-free ranker (spec 2026-10-01): per-spectrum library aggregates and FPNet/library agreement, appended after
the evidence block when `arrays.libagg` is set. Idea from Özer's engine (library block), reimplemented."""
EV2_FEATURES = ("sub_explained", "sub_count", "sub_top10", "sub_rank", "sub_gap", "formula_share", "n_formulas",
                "formula_is_top", "n_heavy", "fp_softmax", "fp_entropy",
                "fp_top2_gap", "fp_tan_thr", "fp_nbits", "analog_top3", "analog_logsum", "analog_n05", "analog_np",
                "analog_np_rank", "mass_error_rank", "n_query_peaks", "analog_x_fz", "frag_x_fz")
"""Second evidence block (sheet 2026-10-20-ranker-feature-families, `src.evidence2`): appended after the library block
when `arrays.ev2` is set. Kept out of the default list so the shipped v42/v43 ranker reads unchanged tables."""
ISDB_FEATURES = ("isdb_score", "isdb_covered", "isdb_z", "isdb_rank", "isdb_gap", "isdb_cov_share")
"""ISDB simulated-library block (second-engine sheet 2026-10-06, ISDB step 2), appended last when `arrays.isdb` is
set; `library_features.isdb_columns`. `isdb_covered` lets the ranker use the similarity only where there is one."""


def candidate_features(arrays: channel2.CandidateArrays, target_mass: float, n_spectra: int,
                       params: channel2.Channel2Params) -> pd.DataFrame:
    """One float32 row per candidate, columns `FEATURES`. Missing FPNet logits give fp_* = 0 and
    fp_rank = n (the formula drops the term then); no analog gives analog_* = 0."""
    n = len(arrays.lib)
    if n == 0:
        return pd.DataFrame({name: np.zeros(0, dtype=np.float32) for name in FEATURES})
    tan, sims = arrays.tanimoto, arrays.analog_sims
    if tan.shape[1]:
        analog = (tan * (sims ** params.sim_power)[None, :]).max(axis=1)
        best = tan.argmax(axis=1)
        best_tan = tan[np.arange(n), best]
        sim_best = np.where(best_tan > 0, sims[best], 0.0)
        max_sim = float(sims.max())
    else:
        analog = best_tan = sim_best = np.zeros(n)
        max_sim = 0.0
    if arrays.fp is None:
        fp_raw = fp_z = fp_gap = np.zeros(n)
        fp_rank = np.full(n, float(n))
        formula_fp = None
    else:
        fp_raw = np.asarray(arrays.fp, dtype=np.float64)
        fp_z = channel2.standardize(fp_raw)
        fp_rank = np.empty(n)
        fp_rank[np.argsort(-fp_raw, kind="stable")] = np.arange(1, n + 1)
        fp_gap = fp_raw.max() - fp_raw
        formula_fp = fp_z
    formula = channel2.combined_score(arrays.lib, analog, dataclasses.replace(params, gate_tau=float("inf")), formula_fp)
    columns = {
        "lib": arrays.lib,
        "mass_error_ppm": arrays.mass_error / target_mass * 1e6,
        "analog_score": analog,
        "best_analog_tanimoto": best_tan,
        "sim_of_best_tanimoto_analog": sim_best,
        "fp_raw": fp_raw,
        "fp_z": fp_z,
        "fp_rank": fp_rank,
        "fp_gap_to_max": fp_gap,
        "analog_gap_to_max": analog.max() - analog,
        "formula_score": formula,
        "n_candidates": np.full(n, float(n)),
        "n_spectra": np.full(n, float(n_spectra)),
        "target_mass": np.full(n, float(target_mass)),
        "max_analog_sim": np.full(n, max_sim),
        "max_lib": np.full(n, float(arrays.lib.max())),
    }
    names = FEATURES
    if arrays.evidence is not None:
        columns.update(arrays.evidence)
        names = names + EVIDENCE_FEATURES
    if arrays.libagg is not None:
        from src import library_features

        columns.update(library_features.libagg_columns(
            arrays.lib, arrays.libagg["per_spectrum"], arrays.libagg["same_adduct"],
            None if arrays.fp is None else fp_raw, analog, arrays.libagg["tan_zero_shift"]))
        names = names + LIBAGG_FEATURES
    if arrays.ev2 is not None:
        from src import evidence2

        columns.update(arrays.ev2)
        columns.update(evidence2.interaction_columns(analog, columns.get("frag_z"), fp_z))
        names = names + EV2_FEATURES
    if arrays.isdb is not None:
        from src import library_features

        columns.update(library_features.isdb_columns(arrays.isdb))
        names = names + ISDB_FEATURES
    return pd.DataFrame({name: np.asarray(columns[name], dtype=np.float32) for name in names})
