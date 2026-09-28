"""Pieces of the ranker training-table build (sub-project C spec, Section 4.3) that are pure
enough to unit-test; the I/O loop is `scripts/build_ranker_dataset.py`."""
import numpy as np
import pandas as pd

from src import class2eval, ranker_features

QUERY_LIBS = {
    "tuning": class2eval.TUNING_LIBS,
    "internal_val_np": class2eval.TUNING_LIBS,
    "report_b": class2eval.REPORT_B_LIBS,
    "report_a": (class2eval.REPORT_LIB,),
}


def internal_val_np(meta: pd.DataFrame, internal_val, pool) -> list[str]:
    """`internal_val` structures in the pool as COCONUT with at least one spectrum in a
    natural-product library (`TUNING_LIBS`); enveda-180-only (drug-like) structures drop out."""
    wanted = set(internal_val)
    np_keys = set(meta.loc[meta["ingest_lib"].isin(class2eval.TUNING_LIBS), "inchikey14"])
    keep = []
    for key in sorted(wanted & np_keys):
        row = pool.row_of.get(key)
        if row is not None and pool.source[row] == "coconut":
            keep.append(key)
    return keep


def mass_chunks(masses: dict, size: int) -> list[list[str]]:
    """Molecules sorted by neutral mass (NaN last) in chunks of `size`, so each chunk's reference
    library only holds rows reachable from a narrow mass range."""
    keys = sorted(masses, key=lambda k: (np.isnan(masses[k]), masses[k] if not np.isnan(masses[k]) else 0.0))
    return [keys[i:i + size] for i in range(0, len(keys), size)]


def molecule_frame(arrays, truth: str, target_mass: float, n_spectra: int, params) -> pd.DataFrame | None:
    """Feature rows of one (molecule, draw) plus `label`, `gated`, `mass_error_da`; None when the
    truth is not a candidate (the group then only appears in groups.parquet, RR 0)."""
    hit = arrays.keys == truth
    if not hit.any():
        return None
    out = ranker_features.candidate_features(arrays, target_mass, n_spectra, params)
    out["label"] = hit.astype(np.int8)
    out["gated"] = arrays.lib >= params.gate_tau
    out["mass_error_da"] = arrays.mass_error
    return out


def combine_parts(parts: list) -> tuple:
    """Concatenate per-chunk (frame, groups) pairs written with chunk-local group ids (0..n-1),
    shifting each chunk's ids by the groups before it, so ids are global and each group's rows
    stay contiguous. (None, None) for no parts."""
    if not parts:
        return None, None
    frames, groups, offset = [], [], 0
    for frame, part_groups in parts:
        frames.append(frame.assign(group=frame["group"].to_numpy() + offset))
        groups.append(part_groups.assign(group=part_groups["group"].to_numpy() + offset))
        offset += len(part_groups)
    return pd.concat(frames, ignore_index=True), pd.concat(groups, ignore_index=True)
