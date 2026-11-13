"""Pieces of the ranker training-table build (sub-project C spec, Section 4.3) that are pure
enough to unit-test; the I/O loop is `scripts/build_ranker_dataset.py`."""
import numpy as np
import pandas as pd

from src import class2eval, ranker_features
from src import pool as pool_mod

QUERY_LIBS = {
    "tuning": class2eval.TUNING_LIBS,
    "internal_val_np": class2eval.TUNING_LIBS,
    "report_b": class2eval.REPORT_B_LIBS,
    "report_a": (class2eval.REPORT_LIB,),
    "class1_tims": ("enveda-180",),
    "e180": ("enveda-180",),
    "pcl_benefit": class2eval.TUNING_LIBS,
}
E180_SIZE, E180_SEED = 500, 0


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


def e180_only(meta: pd.DataFrame, internal_val, size: int = E180_SIZE, seed: int = E180_SEED) -> list[str]:
    """Third local judge (plan 2026-10-12, phase 2.2): `size` structures drawn from the `internal_val` ones (never
    trained on by FPNet R1 / R2) whose every spectrum is in enveda-180, the instrument and source of the test. Nobody
    has published a spectrum of them, so no pretrained simulator saw them and they have no library hit: Class 2 once
    their own spectra are hidden."""
    libs = meta.loc[meta["inchikey14"].isin(set(internal_val)), ["inchikey14", "ingest_lib"]]
    other = set(libs.loc[libs["ingest_lib"] != "enveda-180", "inchikey14"])
    keys = sorted(set(libs["inchikey14"]) - other)
    if len(keys) <= size:
        return keys
    picked = np.random.default_rng(seed).choice(len(keys), size=size, replace=False)
    return sorted(keys[i] for i in picked)


def pcl_benefit_keys(meta: pd.DataFrame, internal_val, pool, pcl_keys) -> list[str]:
    """Benefit cohort of the PubChemLite sheet (2026-11-13, step 0.5): `internal_val` structures (never trained on by
    FPNet or the ranker) with a spectrum in a natural-product library (`TUNING_LIBS`), outside COCONUT (pool row from
    train, or none) and inside PubChemLite (`pcl_keys`). On the test such an answer is reachable only through
    PubChemLite."""
    wanted = set(internal_val) & set(pcl_keys)
    np_keys = set(meta.loc[meta["ingest_lib"].isin(class2eval.TUNING_LIBS), "inchikey14"])
    keep = []
    for key in sorted(wanted & np_keys):
        row = pool.row_of.get(key)
        if row is None or pool.source[row] != "coconut":
            keep.append(key)
    return keep


def mass_chunks(masses: dict, size: int) -> list[list[str]]:
    """Molecules sorted by neutral mass (NaN last) in chunks of `size`, so each chunk's reference
    library only holds rows reachable from a narrow mass range."""
    keys = sorted(masses, key=lambda k: (np.isnan(masses[k]), masses[k] if not np.isnan(masses[k]) else 0.0))
    return [keys[i:i + size] for i in range(0, len(keys), size)]


def molecule_frame(arrays, truth: str, target_mass: float, n_spectra: int, params) -> pd.DataFrame | None:
    """Feature rows of one (molecule, draw) plus `label`, `gated`, `mass_error_da`, `candidate`; None when the
    truth is not a candidate (the group then only appears in groups.parquet, RR 0)."""
    hit = arrays.keys == truth
    if not hit.any():
        return None
    out = ranker_features.candidate_features(arrays, target_mass, n_spectra, params)
    out["label"] = hit.astype(np.int8)
    out["gated"] = arrays.lib >= params.gate_tau
    out["mass_error_da"] = arrays.mass_error
    out["candidate"] = arrays.keys
    return out


def augmented_pool(pool, fp_packed, extra: pd.DataFrame, extra_morgan, extra_fpnet) -> tuple:
    """(pool, FPNet fingerprints) with the `extra` structures added (inchikey14, smiles, neutral_mass, source; none
    already in the pool), re-sorted by neutral mass as every pool lookup assumes."""
    if any(key in pool.row_of for key in extra["inchikey14"]):
        raise ValueError("an extra structure is already in the pool")
    if not len(extra) == len(extra_morgan) == len(extra_fpnet) or extra_fpnet.shape[1] != fp_packed.shape[1]:
        raise ValueError("extra fingerprints do not match the extra structures or the pool's FPNet fingerprints")
    mass = np.concatenate([pool.neutral_mass, extra["neutral_mass"].to_numpy(np.float64)])
    order = np.argsort(mass, kind="stable")
    joined = pool_mod.CandidatePool(
        inchikey14=np.concatenate([pool.inchikey14, extra["inchikey14"].to_numpy(dtype=object)])[order],
        smiles=np.concatenate([pool.smiles, extra["smiles"].to_numpy(dtype=object)])[order],
        neutral_mass=mass[order],
        source=np.concatenate([pool.source, extra["source"].to_numpy(dtype=object)])[order],
        fingerprints=np.concatenate([pool.fingerprints, np.asarray(extra_morgan, dtype=np.uint8)])[order],
    )
    return joined, np.concatenate([np.asarray(fp_packed), np.asarray(extra_fpnet, dtype=np.uint8)])[order]


def extra_exclusions(selection: pd.DataFrame, extra_keys) -> dict:
    """{(molecule, draw): the extra structures that are NOT candidates of that group}: each group competes only with
    the extras selected for it, not with those of other molecules or draws of similar mass."""
    everything = frozenset(extra_keys)
    return {group: everything - set(keys)
            for group, keys in selection.groupby(["molecule", "draw"])["inchikey14"]}


def add_isdb_features(frame: pd.DataFrame) -> pd.DataFrame:
    """The ISDB block (`ranker_features.ISDB_FEATURES`) from the table's `isdb_sim` column, group by group (rows of a
    group contiguous), through the same function as the submission (`library_features.isdb_columns`)."""
    from src import library_features, ranker

    sims = frame["isdb_sim"].to_numpy(np.float64)
    columns = {name: np.empty(len(frame), dtype=np.float32) for name in ranker_features.ISDB_FEATURES}
    start = 0
    for size in ranker.group_sizes(frame["group"].to_numpy()):
        for name, values in library_features.isdb_columns(sims[start:start + size]).items():
            columns[name][start:start + size] = values
        start += size
    return frame.assign(**columns)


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


def class1_assignment(meta: pd.DataFrame, keys, query_libs) -> dict:
    """Class-1 condition (sub-project C, section 8): each molecule queries from its query library
    with the most spectra (ties alphabetical) and keeps its spectra in every OTHER library as
    public references. Molecules with no spectrum outside that library cannot be Class 1 and are
    left out."""
    wanted = set(keys)
    rows = meta.loc[meta["inchikey14"].isin(wanted), ["inchikey14", "ingest_lib"]]
    counts = rows.groupby(["inchikey14", "ingest_lib"]).size()
    out = {}
    for key, per_lib in counts.groupby(level=0):
        per_lib = per_lib.droplevel(0)
        in_query = per_lib[per_lib.index.isin(query_libs)]
        if in_query.empty:
            continue
        best = sorted(in_query.index, key=lambda lib: (-in_query[lib], lib))[0]
        if (per_lib.index != best).any():
            out[key] = best
    return out


def instrument_family(instrument_type: pd.Series) -> pd.Series:
    """Coarse instrument family of each raw `instrument_type` (tims, orbitrap, qtof, qqq, iontrap, unknown); Orbitrap
    and other FT analysers (QFT, ITFT, Exactive) are one family. Checked in that order, so "LC-ESI-ITFT" is orbitrap."""
    raw = instrument_type.astype(object).where(instrument_type.notna(), "").astype(str).str.lower()
    out = pd.Series("unknown", index=instrument_type.index, dtype=object)
    rules = (("tims", ("tims",)), ("orbitrap", ("orbitrap", "ft", "exactive")), ("qtof", ("tof",)), ("qqq", ("qq",)),
             ("iontrap", ("trap", "-it", "qit")))
    for family, needles in reversed(rules):  # first rule wins: apply the last ones first
        out[raw.str.contains("|".join(needles), regex=True).to_numpy()] = family
    return out


def class1x_assignment(meta: pd.DataFrame, assignment: dict) -> tuple[dict, np.ndarray]:
    """Cross-instrument Class 1 (idea from a public CASMI 2026 pipeline, sheet 2026-11-10): on the test a timsTOF query
    only finds references measured on OTHER instruments. On top of `class1_assignment`'s query library, every spectrum
    of the molecule from the same instrument families as its query rows is hidden as well (unknown instruments stay).
    Molecules left without any reference spectrum are dropped (no longer queries: their spectra stay references).
    Returns (kept assignment, mask of `meta` rows hidden from the references = query rows + same-family rows)."""
    family = instrument_family(meta["instrument_type"]).to_numpy()
    keys, libs = meta["inchikey14"].to_numpy(), meta["ingest_lib"].to_numpy()
    held = pd.Series(keys).map(assignment).to_numpy()
    is_query = libs == held
    query_fams = {}
    for key, fam in zip(keys[is_query], family[is_query]):
        if fam != "unknown":
            query_fams.setdefault(key, set()).add(fam)
    same_family = np.array([h is not None and h == h and f in query_fams.get(k, ()) for k, h, f in zip(keys, held, family)])
    hidden = is_query | same_family
    in_held = pd.notna(held)
    has_ref = set(keys[in_held & ~hidden])
    kept = {k: lib for k, lib in assignment.items() if k in has_ref}
    hidden &= pd.Series(keys).isin(set(kept)).to_numpy()
    return kept, hidden


def class1_tims_keys(rows: pd.DataFrame) -> list[str]:
    """Test-like Class-1 molecules (gate-free ranker spec, 3.4): an enveda-180 (timsTOF) spectrum to query with and
    at least one spectrum from a non-timsTOF instrument to stay as the public reference."""
    tims = rows["instrument_type"].astype(str).str.contains("tims", case=False).to_numpy()
    e180 = set(rows.loc[(rows["ingest_lib"] == "enveda-180").to_numpy() & tims, "inchikey14"])
    other = set(rows.loc[~tims, "inchikey14"])
    return sorted(e180 & other)
