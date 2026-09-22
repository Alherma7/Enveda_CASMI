"""Channel 1 evaluation sets (plan amendment 2026-09-21, point 2).

Channel 1 only evaluates tier1_sim (a reference spectrum survives) vs. no
reference -- these builders produce the query/reference splits for the
amendment's three evaluation sets:
(a) `build_np_examples_query_set`: enveda-np-examples spectra as queries
    (250 molecules, timsTOF), removing only their own spectra from the
    reference and keeping every other library's spectra of the same
    molecules -- primary, report-only.
(b) `src.casmi2017.load_casmi2017_use_b`: CASMI 2017 spectra as queries,
    structures stay in the reference -- secondary, report-only.
(c) the support cohort ({riken, massbank, mona, msdial}) uses
    `src.tiersim`'s existing query/library split directly, with near-
    duplicates collapsed via `src.dedup` before the paired gate.
"""
import numpy as np
import pandas as pd

SINGLE_ENERGY_VALUES = (35.0, 80.0)


def _is_single_energy(collision_energy_ev, values=SINGLE_ENERGY_VALUES) -> bool:
    """Whether a row's `collision_energy_ev` is a single known value drawn
    from `values` (e.g. the enveda-np-examples-only 35/80 eV protocol)."""
    arr = np.atleast_1d(collision_energy_ev) if collision_energy_ev is not None else np.array([])
    return len(arr) == 1 and float(arr[0]) in values


def build_np_examples_query_set(
    train_df: pd.DataFrame, ingest_lib: str = "enveda-np-examples"
) -> tuple[pd.DataFrame, pd.Series]:
    """Query = every row of `ingest_lib` (`molecule_id` = `inchikey14`).
    Reference = every OTHER row of `train_df`, i.e. `ingest_lib`'s own
    spectra are removed from the reference but every other library's
    spectra of the same molecules stay -- per the amendment, this is the
    only removal Channel 1's primary evaluation set makes.

    `query_df` carries an `is_single_energy_3580` flag (rows whose
    collision energy is a lone 35 or 80 eV reading, a protocol unique to
    this library with no equivalent elsewhere) so callers can report MRR
    with and without those rows, per the amendment.
    """
    query_df = train_df.loc[train_df["ingest_lib"] == ingest_lib].copy()
    query_df["molecule_id"] = query_df["inchikey14"]
    query_df["is_single_energy_3580"] = query_df["collision_energy_ev"].apply(_is_single_energy)

    library_mask = train_df["ingest_lib"] != ingest_lib
    return query_df, library_mask
