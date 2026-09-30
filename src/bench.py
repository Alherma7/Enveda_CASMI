"""Isomer bench (plan 2026-09-30-isomer-bench): same-formula isomer panels cut from the ranker
tables, per-source panels, test-like Class-1 weights and the public-LB paired standard error.
Ranker tables are sorted by `group` with contiguous groups."""
import numpy as np
import pandas as pd

from src import ranker

SAME_FORMULA_TOL_DA = 1e-6
PANEL_K = 30
N_PUBLIC = 133  # ~400 test molecules, public share assumed 1/3 (forum: "about 130")
EDGES = np.array([0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0001])
W_ANALOG = 16.0
SOURCE_OF_LIB = {"gnps": "gnps", "riken": "riken", "pluskal_ms2": "pluskal_ms2", "massbank": "massbank",
                 "mona": "mona+msdial", "msdial": "mona+msdial"}


def formula_scores(frame: pd.DataFrame, v: float) -> np.ndarray:
    """Shipped Channel 2 score before the gate: lib + 16 * analog + v * fp_z."""
    return (frame["lib"].to_numpy(np.float64) + W_ANALOG * frame["analog_score"].to_numpy(np.float64)
            + v * frame["fp_z"].to_numpy(np.float64))


def same_formula_as_truth(frame: pd.DataFrame) -> np.ndarray:
    """Candidates whose |mass error| equals the truth's (same monoisotopic mass); False without a truth."""
    truth_err = frame.loc[frame["label"] == 1].groupby("group")["mass_error_da"].first()
    ref = frame["group"].map(truth_err).to_numpy(np.float64)
    return np.abs(frame["mass_error_da"].to_numpy(np.float64) - ref) <= SAME_FORMULA_TOL_DA


def _slices(group_ids: np.ndarray):
    starts = np.flatnonzero(np.r_[True, group_ids[1:] != group_ids[:-1]])
    ends = np.r_[starts[1:], len(group_ids)]
    return zip(starts, ends)


def build_panel(frame: pd.DataFrame, scores, gate_tau: float = 0.8, k: int = PANEL_K) -> pd.DataFrame:
    """Truth + its top-k wrong same-formula rivals under `scores` (gate-preserving order); groups
    without a truth or without any rival are dropped."""
    scores = np.asarray(scores, dtype=np.float64)
    same = same_formula_as_truth(frame)
    label = frame["label"].to_numpy()
    lib = frame["lib"].to_numpy(np.float64)
    mass_error = frame["mass_error_da"].to_numpy(np.float64)
    keep = np.zeros(len(frame), dtype=bool)
    for start, end in _slices(frame["group"].to_numpy()):
        idx = np.arange(start, end)[same[start:end]]
        truth = idx[label[idx] == 1]
        if len(truth) == 0 or len(idx) == len(truth):
            continue
        order = idx[ranker.order_candidates(scores[idx], lib[idx], gate_tau, mass_error[idx])]
        keep[order[label[order] == 0][:k]] = True
        keep[truth] = True
    return frame[keep]


def molecule_sources(meta: pd.DataFrame, cohorts: dict) -> pd.Series:
    """Panel name per bench molecule: dominant ingest_lib for tuning/report_b, `timstof_np` for report_a."""
    keys = set(cohorts["tuning"]) | set(cohorts["report_b"])
    sub = meta[meta["inchikey14"].isin(keys)]
    dominant = sub.groupby("inchikey14")["ingest_lib"].agg(lambda s: s.value_counts().index[0])
    out = dominant.map(SOURCE_OF_LIB).dropna()
    out = pd.concat([out, pd.Series("timstof_np", index=list(cohorts["report_a"]))])
    return out.sort_index()


def class1_weights(groups1: pd.DataFrame, target_truth_lib: np.ndarray) -> pd.Series:
    """Per-group weight = target bin share / own bin share of truth_lib, renormalised to the group count."""
    n_bins = len(EDGES) - 1
    p_target = np.histogram(target_truth_lib, EDGES)[0] / len(target_truth_lib)
    own = groups1["truth_lib"].to_numpy(np.float64)
    p_own = np.histogram(own, EDGES)[0] / len(own)
    ratio = np.divide(p_target, p_own, out=np.zeros(n_bins), where=p_own > 0)
    w = pd.Series(ratio[np.clip(np.digitize(own, EDGES) - 1, 0, n_bins - 1)], index=groups1["group"].to_numpy())
    return w * (len(w) / w.sum())


def weighted_mean(values: pd.Series, weights: pd.Series | None) -> float:
    if weights is None:
        return float(values.mean())
    w = weights.reindex(values.index).fillna(0.0)
    return float((values * w).sum() / w.sum())


def lb_paired_se(diff_per_molecule, n_public: int = N_PUBLIC) -> float:
    """Standard error of the public-LB difference between two submissions, from per-molecule RR differences."""
    return float(np.std(np.asarray(diff_per_molecule, dtype=np.float64), ddof=1) / np.sqrt(n_public))


def lb_paired_se_single_draw(diff: pd.Series, n_public: int = N_PUBLIC) -> float:
    """LB paired SE from per-(molecule, draw) differences (MultiIndex, draw last): the test scores one
    draw per molecule, so use the within-draw variance averaged over draws, not the variance of
    molecule means (which averages the draw noise away and is ~20% too small; Opus review 2026-09-30)."""
    per_draw = diff.groupby(level=-1).var(ddof=1)
    return float(np.sqrt(per_draw.mean()) / np.sqrt(n_public))
