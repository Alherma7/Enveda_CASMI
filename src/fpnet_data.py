"""Leak-free data definition for sub-project B (FPNet spec, Section 1): the
frozen evaluation cohorts, the structures FPNet may train on, and the check
that the two never meet. Membership uses Python sets (object-dtype keys; see
the np.isin incident in README)."""
import json
from pathlib import Path

import numpy as np

from src import config

FPNET_DIR = config.DATA_PROCESSED_DIR / "fpnet"
COHORTS_JSON = FPNET_DIR / "cohorts.json"
INTERNAL_VAL_FRACTION = 0.05
EVALUATION_COHORTS = ("tuning", "report_a", "report_b")


def training_keys(all_keys, cohorts: dict) -> set:
    held = set()
    for keys in cohorts.values():
        held |= set(keys)
    return set(all_keys) - held


def all_keys(cohorts: dict) -> set:
    """Every structure of every cohort: the training set of a full-train run, which holds nothing out."""
    return set().union(*map(set, cohorts.values()))


def assert_no_leak(train_keys, cohorts: dict) -> None:
    train_keys = set(train_keys)
    leaks = {name: sorted(train_keys & set(keys))[:5] for name, keys in cohorts.items() if train_keys & set(keys)}
    if leaks:
        raise AssertionError(f"evaluation structures in FPNet training data: {leaks}")


def internal_split(keys, fraction: float = INTERNAL_VAL_FRACTION, seed: int = config.RANDOM_STATE):
    """(train, val) by structure; val is `fraction` of the keys, seeded. Val is
    used only for early stopping and training curves (spec Section 1)."""
    keys = sorted(set(keys))
    n_val = int(round(len(keys) * fraction))
    rng = np.random.default_rng(seed)
    val = set(rng.choice(np.array(keys, dtype=object), size=n_val, replace=False).tolist()) if n_val else set()
    return [k for k in keys if k not in val], sorted(val)


def save_cohorts(path: Path, cohorts: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({name: sorted(keys) for name, keys in cohorts.items()}, indent=0))


def load_cohorts(path: Path = COHORTS_JSON) -> dict:
    return json.loads(Path(path).read_text())
