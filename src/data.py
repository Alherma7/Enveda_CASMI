"""Loading and leakage-safe splitting for CASMI 2026 spectra data."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src import config


def load_raw_data(path: Path) -> pd.DataFrame:
    """Read a competition parquet file into a DataFrame."""
    return pd.read_parquet(path)


def split_by_inchikey14(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = config.RANDOM_STATE,
    group_col: str = "inchikey14",
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Group K-Fold split on `group_col` so one structure's spectra never
    span train and validation (spec Section 4.1). `GroupKFold` has no
    `random_state` — determinism instead comes from row order, so this
    function does not shuffle; callers wanting a fresh grouping should
    shuffle `df` themselves before calling, with `random_state` as the seed.
    """
    rng = np.random.default_rng(random_state)
    shuffled_positions = rng.permutation(len(df))
    groups = df[group_col].to_numpy()[shuffled_positions]

    gkf = GroupKFold(n_splits=n_splits)
    folds = []
    for train_pos, val_pos in gkf.split(np.zeros(len(df)), groups=groups):
        folds.append((shuffled_positions[train_pos], shuffled_positions[val_pos]))
    return folds


def save_output(df: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame to CSV without the pandas index column."""
    df.to_csv(path, index=False)
