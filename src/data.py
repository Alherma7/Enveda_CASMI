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
    span train and validation (spec Section 4.1). Uses `GroupKFold`'s native
    `shuffle=True, random_state=...` (sklearn >= 1.4) to control the
    group-to-fold assignment: without shuffling, `GroupKFold` assigns groups
    to folds via a deterministic greedy bin-packing (sorted by descending
    group size, ties broken by group label) that ignores row order entirely,
    so a caller-side row shuffle has no effect on which group lands in which
    fold. Passing `shuffle=True` makes sklearn shuffle the groups internally
    before bin-packing, and `random_state` seeds that shuffle.
    """
    gkf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    groups = df[group_col].to_numpy()
    return list(gkf.split(np.zeros(len(df)), groups=groups))


def save_output(df: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame to CSV without the pandas index column."""
    df.to_csv(path, index=False)
