"""Trained candidate ranker (sub-project C spec, Section 4.2): LightGBM lambdarank, one group
per (molecule, draw), saved as a text model file (portable across LightGBM versions, unlike a
pickled sklearn model). Ordering keeps the Channel 2 library gate: candidates with
lib >= gate_tau first by lib, then the rest by model score, ties by smaller mass error."""
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src import config
from src.ranker_features import EV2_FEATURES, EVIDENCE_FEATURES, FEATURES, ISDB_FEATURES, LIBAGG_FEATURES

ALL_FEATURES = FEATURES + EVIDENCE_FEATURES + LIBAGG_FEATURES + EV2_FEATURES + ISDB_FEATURES

PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "eval_at": [25],
    "num_leaves": 15,
    "min_data_in_leaf": 50,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "lambdarank_truncation_level": 25,
    "seed": config.RANDOM_STATE,
    "deterministic": True,
    "force_row_wise": True,
    "verbose": -1,
}


def group_sizes(group_ids) -> np.ndarray:
    ids = np.asarray(group_ids)
    if len(ids) == 0:
        return np.zeros(0, dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    if len(np.unique(ids)) != len(starts):
        raise ValueError("the rows of each group must be contiguous")
    return np.diff(np.r_[starts, len(ids)])


def _dataset(frame: pd.DataFrame, feature_names, reference=None, weight_col: str | None = None) -> lgb.Dataset:
    return lgb.Dataset(
        frame[list(feature_names)].to_numpy(dtype=np.float32),
        label=frame["label"].to_numpy(),
        weight=None if weight_col is None else frame[weight_col].to_numpy(np.float64),
        group=group_sizes(frame["group"].to_numpy()),
        feature_name=list(feature_names),
        reference=reference,
        free_raw_data=False,
    )


def train(frame: pd.DataFrame, feature_names=FEATURES, num_boost_round: int = 2000,
          valid: pd.DataFrame | None = None, early_stopping_rounds: int = 100,
          monotone: dict | None = None, params: dict | None = None, weight_col: str | None = None) -> lgb.Booster:
    """`monotone`: {feature: +1 / -1} LightGBM monotone constraints, e.g. {"lib": 1} so a library
    match can never lower a candidate's score (Class-2-only data teaches the opposite; LB 2026-09-28).
    `params` overrides entries of PARAMS (e.g. the evidence ranker's leaves / learning rate / seed).
    `weight_col`: per-row weights from that column, constant within a group (gate-free ranker regime weights)."""
    params = {**PARAMS, **(params or {})}
    if monotone:
        unknown = set(monotone) - set(feature_names)
        if unknown:
            raise ValueError(f"monotone constraints on features the model does not use: {sorted(unknown)}")
        params["monotone_constraints"] = [int(monotone.get(name, 0)) for name in feature_names]
    train_set = _dataset(frame, feature_names, weight_col=weight_col)
    kwargs = {}
    if valid is not None:
        kwargs["valid_sets"] = [_dataset(valid, feature_names, reference=train_set, weight_col=weight_col)]
        kwargs["callbacks"] = [lgb.early_stopping(early_stopping_rounds, verbose=False)]
    return lgb.train(params, train_set, num_boost_round=num_boost_round, **kwargs)


def predict(model: lgb.Booster, features: pd.DataFrame) -> np.ndarray:
    x = features[model.feature_name()].to_numpy(dtype=np.float32)
    best = model.best_iteration
    return np.asarray(model.predict(x, num_iteration=best if best and best > 0 else None), dtype=np.float64)


def order_candidates(scores, lib, gate_tau: float, mass_error) -> np.ndarray:
    lib = np.asarray(lib, dtype=np.float64)
    gated = lib >= gate_tau
    key = np.where(gated, lib, np.asarray(scores, dtype=np.float64))
    return np.lexsort((np.asarray(mass_error), -key, ~gated))


def order_candidates_pinned(scores, lib, gate_tau: float, mass_error, formula_score) -> np.ndarray:
    """Evidence ranker (spec 2026-09-30, 3.1): gated first by lib; below the gate, library-hit candidates keep the
    formula's slots and lib = 0 candidates fill the other slots in model order (ties by mass error). With
    `scores = formula_score` it is exactly `order_candidates` on the formula."""
    lib = np.asarray(lib, dtype=np.float64)
    mass_error = np.asarray(mass_error, dtype=np.float64)
    formula_order = order_candidates(formula_score, lib, gate_tau, mass_error)
    gated = lib[formula_order] >= gate_tau
    rest = formula_order[~gated]
    free = lib[rest] == 0
    movers = rest[free]
    movers = movers[np.lexsort((mass_error[movers], -np.asarray(scores, dtype=np.float64)[movers]))]
    merged = rest.copy()
    merged[free] = movers
    return np.concatenate([formula_order[gated], merged])


class Bag:
    """Seed bag (evidence ranker): members share one feature list; `predict` averages their scores, each at its own
    best iteration. Duck-types the parts of `lgb.Booster` that `predict` / `uses_evidence` / the submission use."""

    best_iteration = 0

    def __init__(self, models):
        names = [tuple(m.feature_name()) for m in models]
        if not models or len(set(names)) != 1:
            raise ValueError("a bag needs at least one model and one shared feature list")
        self.models = list(models)

    def feature_name(self):
        return self.models[0].feature_name()

    def num_trees(self):
        return sum(m.num_trees() for m in self.models)

    def predict(self, x, num_iteration=None):
        return np.mean([m.predict(x, num_iteration=m.best_iteration if m.best_iteration > 0 else None)
                        for m in self.models], axis=0)


def load_bag(paths, feature_names=ALL_FEATURES) -> Bag:
    return Bag([load(p, feature_names) for p in paths])


def order_candidates_free(scores, mass_error) -> np.ndarray:
    """Gate-free ranker (spec 2026-10-01, 3.6): model score descending, ties by smaller mass error."""
    return np.lexsort((np.asarray(mass_error, dtype=np.float64), -np.asarray(scores, dtype=np.float64)))


def uses_libagg(model) -> bool:
    """A model trained with any library-aggregate feature is gate-free: it needs the libagg block and the free order."""
    return any(name in LIBAGG_FEATURES for name in model.feature_name())


def uses_isdb(model) -> bool:
    """A model trained with any ISDB feature needs the simulated library at inference."""
    return any(name in ISDB_FEATURES for name in model.feature_name())


def uses_ev2(model) -> bool:
    """A model trained with any second-evidence feature (sheet 2026-10-20) needs the EV2 block (RDKit) at inference."""
    return any(name in EV2_FEATURES for name in model.feature_name())


def uses_evidence(model) -> bool:
    """A model trained with any evidence feature needs the evidence block and the pinned ordering."""
    return any(name in EVIDENCE_FEATURES for name in model.feature_name())


def save(model: lgb.Booster, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(path))


def load(path, feature_names=ALL_FEATURES) -> lgb.Booster:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    model = lgb.Booster(model_file=str(path))
    unknown = [name for name in model.feature_name() if name not in set(feature_names)]
    if unknown:  # a subset is fine (e.g. the no-lib variant); a feature the code cannot compute is not
        raise ValueError(f"{path} uses features the code does not compute: {unknown}")
    return model
