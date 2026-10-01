"""Evaluation helpers for the trained ranker (sub-project C spec, Section 5): molecule folds,
RR@25 per (molecule, draw) group under the gate-preserving order, out-of-fold cross-validation
and paired bootstrap deltas. Molecule sets are Python sets / pandas `isin`, never `np.isin` on
object arrays (README Task 9 incident)."""
import numpy as np
import pandas as pd

from src import config, evaluate, ranker
from src.ranker_features import FEATURES


def assign_folds(molecules, n_splits: int = 5, seed: int = config.RANDOM_STATE) -> dict:
    keys = sorted(set(molecules))
    order = np.random.default_rng(seed).permutation(len(keys))
    return {keys[i]: j % n_splits for j, i in enumerate(order)}


def _group_slices(group_ids: np.ndarray):
    sizes = ranker.group_sizes(group_ids)
    start = 0
    for size in sizes:
        yield group_ids[start], slice(start, start + size)
        start += size


def group_rr(frame: pd.DataFrame, scores, gate_tau: float, k: int = config.TOPN, pinned: bool = False,
             free: bool = False) -> pd.Series:
    """RR@k per group; `pinned`: the evidence ranker's order (library-hit candidates keep their formula slots,
    frame["formula_score"] needed); `free`: the gate-free ranker's order (score only, ties by mass error)."""
    scores = np.asarray(scores, dtype=np.float64)
    formula = frame["formula_score"].to_numpy(dtype=np.float64) if pinned else None
    lib = frame["lib"].to_numpy(dtype=np.float64)
    mass_error = frame["mass_error_da"].to_numpy(dtype=np.float64)
    label = frame["label"].to_numpy()
    out = {}
    for group, part in _group_slices(frame["group"].to_numpy()):
        if free:
            order = ranker.order_candidates_free(scores[part], mass_error[part])
        elif pinned:
            order = ranker.order_candidates_pinned(scores[part], lib[part], gate_tau, mass_error[part], formula[part])
        else:
            order = ranker.order_candidates(scores[part], lib[part], gate_tau, mass_error[part])
        hit = np.flatnonzero(label[part][order] == 1)
        out[group] = 1.0 / (hit[0] + 1) if len(hit) and hit[0] < k else 0.0
    return pd.Series(out, dtype=np.float64)


def molecule_rr(groups: pd.DataFrame, rr_by_group: pd.Series) -> pd.Series:
    rr = groups["group"].map(rr_by_group).fillna(0.0).to_numpy()
    return pd.Series(rr, index=groups["molecule"].to_numpy()).groupby(level=0).mean()


def cross_validate(frame: pd.DataFrame, groups: pd.DataFrame, folds: dict, extra_molecules=frozenset(),
                   fraction: float = 1.0, feature_names=FEATURES, gate_tau: float = 0.8,
                   seed: int = config.RANDOM_STATE, by_group: bool = False,
                   monotone: dict | None = None) -> tuple[pd.Series, list[int]]:
    """Fold k is scored by a model trained on the folds other than k and k+1 (plus
    `extra_molecules`, never scored), early-stopped on fold k+1. `fraction` < 1 subsamples the
    training molecules (learning curve). Gated rows never enter training. `by_group`: return the
    OOF RR of each scored group (to score conditions separately) instead of the molecule mean."""
    n_splits = max(folds.values()) + 1
    row_fold = frame["molecule"].map(folds)
    trainable = ~frame["gated"].to_numpy(dtype=bool)
    rng = np.random.default_rng(seed)
    parts, iterations = [], []
    for k in range(n_splits):
        v = (k + 1) % n_splits
        train_mols = sorted({m for m, f in folds.items() if f not in (k, v)} | set(extra_molecules))
        if fraction < 1.0:
            size = max(1, int(round(fraction * len(train_mols))))
            train_mols = rng.choice(np.array(train_mols, dtype=object), size=size, replace=False).tolist()
        in_train = frame["molecule"].isin(set(train_mols)).to_numpy() & trainable
        in_valid = (row_fold == v).to_numpy() & trainable
        model = ranker.train(frame[in_train], feature_names, valid=frame[in_valid], monotone=monotone)
        iterations.append(int(model.best_iteration))
        test = frame[(row_fold == k).to_numpy()]
        parts.append(group_rr(test, ranker.predict(model, test), gate_tau))
    rr = pd.concat(parts)
    if by_group:
        return rr, iterations
    scored = groups[groups["molecule"].isin(set(folds))]
    return molecule_rr(scored, rr), iterations


def paired_delta(a: pd.Series, b: pd.Series) -> dict:
    diff = (a - b.reindex(a.index)).to_numpy()
    low, high = evaluate.paired_bootstrap_ci(diff, random_state=config.RANDOM_STATE)
    return {"mean": float(diff.mean()), "ci_low": float(low), "ci_high": float(high), "n": int(len(diff))}
