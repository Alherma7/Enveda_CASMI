"""Loading and leakage-safe splitting for CASMI 2026 spectra data."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.model_selection import GroupKFold

from src import config

METADATA_COLUMNS = [
    "ingest_lib",
    "adduct",
    "inchikey14",
    "normalized_smiles",
    "precursor_mz",
    "num_peaks",
]
"""The non-spectral columns every Channel 1 cohort/split/labelling step needs.

Everything up to and including "which reference rows can this query's ppm
window reach" is decided from these alone -- see `load_metadata`.
"""

SPECTRAL_COLUMNS = ["ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"]
"""The variable-length array columns. These are what make the file big."""


def load_raw_data(path: Path) -> pd.DataFrame:
    """Read a competition parquet file into a DataFrame.

    **Memory warning:** on the real `train.parquet` this materialises every
    column, including the two variable-length spectral-array columns, which
    are 6.05 GB uncompressed between them (measured from the file's own
    parquet column statistics) for ~7 GB in pandas. On a 16 GB machine with
    a browser and an IDE open there is typically 4-8 GB actually free, so
    this call alone can push the process into swap -- which presents as
    *low* CPU with no progress, not a busy loop. Prefer `load_metadata` plus
    `load_rows_by_position` for anything that does not genuinely need every
    spectrum in memory at once.
    """
    return pd.read_parquet(path)


def load_metadata(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Read only the non-spectral columns of a competition parquet file.

    ~294 MB and well under a second for the real 2.5M-row `train.parquet`,
    against ~7 GB for `load_raw_data`. The returned frame's index is a
    `RangeIndex`, so its labels are also the file's positional row numbers
    and can be handed straight to `load_rows_by_position`.
    """
    return pd.read_parquet(path, columns=list(columns or METADATA_COLUMNS))


def load_rows_by_position(
    path: Path,
    row_positions,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Read only the given rows of a parquet file, one row group at a time,
    so the whole file is never resident.

    `row_positions` are positional row numbers in file order -- i.e. the
    index labels of a `load_metadata` frame. The result is indexed by those
    same positions (ascending, deduplicated), so it aligns with masks and
    `pd.Index` selections built against the metadata frame.

    Three details carry the memory behaviour, all measured on the real
    2.5M-row `train.parquet` extracting 20,000 scattered rows of the two
    spectral columns:

    1. **Selection happens in Arrow, before `to_pandas`.** Converting a
       `list<double>` column to pandas builds one Python-owned numpy array
       per row, so converting a row group and *then* subsetting it creates
       ~260,000 throwaway numpy objects per group; that version peaked at
       8.1 GB of RSS -- worse than reading the whole file.
    2. **One row group at a time, not `iter_batches`.** `iter_batches` reads
       ahead across row groups regardless of `batch_size`, and peaked at
       3.1 GB. Explicit `read_row_group` calls peak at one group's buffers.
    3. **`release_unused()` after each group.** Arrow's memory pool holds
       freed buffers for reuse, so without this RSS ratchets up to 1.6 GB
       across the scan.

    Together: **408 MB peak**, versus 3.1-8.1 GB for the alternatives, at
    the same ~15 s. Row groups containing none of the wanted rows are never
    read at all.
    """
    positions = np.unique(np.asarray(row_positions, dtype=np.int64))
    parquet_file = pq.ParquetFile(path)
    columns = list(columns) if columns is not None else None
    pool = pa.default_memory_pool()

    if len(positions) == 0:
        empty = parquet_file.schema_arrow.empty_table()
        return (empty.select(columns) if columns is not None else empty).to_pandas()

    kept = []
    start = 0
    for row_group in range(parquet_file.metadata.num_row_groups):
        stop = start + parquet_file.metadata.row_group(row_group).num_rows
        lo = np.searchsorted(positions, start, side="left")
        hi = np.searchsorted(positions, stop, side="left")
        if hi > lo:
            table = parquet_file.read_row_group(row_group, columns=columns)
            kept.append(table.take(pa.array(positions[lo:hi] - start)).combine_chunks())
            del table
            pool.release_unused()
        start = stop

    frame = (kept[0] if len(kept) == 1 else pa.concat_tables(kept)).to_pandas()
    del kept
    pool.release_unused()
    frame.index = pd.Index(positions)
    return frame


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

    **Performance note (2026-09-22 fix):** `group_col` as `df[group_col].to_numpy()`
    is numpy `object` dtype for a string column (like `inchikey14`) -- boxed
    Python `str`, not numpy's native fixed-width unicode. `GroupKFold`'s
    internals call `np.isin` on the groups array, and `np.isin` on `object`
    dtype falls back to an O(len(groups) * len(test_group_ids)) per-element
    Python `__eq__` loop instead of its fast sorted/hashed path -- confirmed
    (via a synthetic reproduction at this project's real scale, 2.5M rows /
    ~275k unique `inchikey14`) to take 3+ minutes for just the first fold.
    This was the actual root cause of a real multi-hour stall this session,
    initially misdiagnosed as a memory problem. Integer codes
    (`pd.factorize`) carry the exact same group identity/equality
    information `GroupKFold` needs and let `np.isin` use its fast path --
    measured well under a second at the same real scale.
    """
    gkf = GroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    groups = pd.factorize(df[group_col])[0]
    return list(gkf.split(np.zeros(len(df)), groups=groups))


def save_output(df: pd.DataFrame, path: Path) -> None:
    """Write a DataFrame to CSV without the pandas index column."""
    df.to_csv(path, index=False)
