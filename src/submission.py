"""Build a competition `submission.csv`: Channel 1 alone
(`build_channel1_submission`) or Channel 1 + Channel 2
(`build_channel2_submission`, candidate pool + analog propagation).

The competition is a code competition: a Kaggle notebook reads the hidden
test parquet offline and must write one row per `molecule_id`, with 1-25
semicolon-separated SMILES and no nulls (overview.txt, "Submission File").
This module is the whole pipeline behind that notebook, so the notebook
itself stays a thin wrapper and the logic is unit-tested here.

Channel 1 only proposes structures that have a reference spectrum within
the ppm window. Molecules it cannot fill (no reference, or fewer than
`topn` candidates) are padded with the train structures closest in neutral
mass -- not a real retrieval channel, just a guarantee that every row has
25 valid guesses instead of being rejected or left short.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src import analogs, candidates, channel1, channel2, config, data, features
from src import pool as pool_mod

FALLBACK_SMILES = "CCO"
"""Last-resort guess for a molecule with no usable neutral mass at all
(every spectrum on an adduct outside `config.ADDUCTS`). The sample
submission uses the same placeholder."""


def structure_mass_table(meta: pd.DataFrame) -> pd.DataFrame:
    """One row per train `inchikey14` with its median neutral mass over the
    rows whose adduct is in `config.ADDUCTS`, sorted by mass. Used only for
    the nearest-mass padding."""
    mass = features.neutral_mass(meta["precursor_mz"].to_numpy(), meta["adduct"].to_numpy())
    table = (
        pd.DataFrame({"inchikey14": meta["inchikey14"].to_numpy(), "neutral_mass": mass})
        .dropna(subset=["neutral_mass"])
        .groupby("inchikey14", sort=False)["neutral_mass"]
        .median()
        .reset_index()
    )
    return table.sort_values("neutral_mass", ignore_index=True)


def molecule_masses(test_df: pd.DataFrame) -> dict[str, float]:
    """Median neutral mass per `molecule_id` across its spectra (NaN when
    none of its adducts is in `config.ADDUCTS`). Multi-adduct neutral masses
    agree to a median ~1.2 ppm (EDA section 4), so the median is safe."""
    mass = features.neutral_mass(test_df["precursor_mz"].to_numpy(), test_df["adduct"].to_numpy())
    return (
        pd.Series(mass, index=test_df["molecule_id"].to_numpy())
        .groupby(level=0)
        .median()
        .to_dict()
    )


def pad_with_nearest_mass(
    ranked_keys: list[str],
    target_mass: float,
    structure_table: pd.DataFrame,
    topn: int = config.TOPN,
) -> list[str]:
    """Append the train structures closest to `target_mass` (skipping ones
    already in `ranked_keys`) until the list has `topn` entries. Returns
    `ranked_keys[:topn]` unchanged when it is already full or the mass is
    NaN."""
    keys = list(dict.fromkeys(ranked_keys))[:topn]
    if len(keys) >= topn or np.isnan(target_mass) or structure_table.empty:
        return keys
    distance = np.abs(structure_table["neutral_mass"].to_numpy() - target_mass)
    seen = set(keys)
    for i in np.argsort(distance, kind="stable"):
        key = structure_table["inchikey14"].iat[i]
        if key not in seen:
            keys.append(key)
            seen.add(key)
            if len(keys) == topn:
                break
    return keys


DEDUP_SPARE = 10
"""Extra candidates kept past `topn` when the list is de-duplicated by the
metric identity, so the slots freed by repeats can be refilled."""


def dedup_by_metric_key(smiles: list[str]) -> list[str]:
    """Keep the first SMILES of each metric identity (stereo-free,
    tautomer-canonical InChIKey14, `evaluate.canonicalize_to_inchikey14`), in
    order. The metric only scores the first guess that matches, so a repeat
    is a wasted slot; removing it can only move later candidates up. SMILES
    the metric cannot parse are left where they are."""
    from src import evaluate  # RDKit only on this path

    seen, kept = set(), []
    for candidate in smiles:
        key = evaluate.canonicalize_to_inchikey14(candidate)
        if key is not None:
            if key in seen:
                continue
            seen.add(key)
        kept.append(candidate)
    return kept


def format_submission(
    molecule_ids,
    ranked_keys_by_molecule: dict[str, list[str]],
    smiles_lookup: dict[str, str],
    topn: int = config.TOPN,
    metric_dedup: bool = False,
) -> pd.DataFrame:
    """One row per unique `molecule_id` (in first-seen order), SMILES joined
    by ';'. Keys missing from `smiles_lookup` are dropped; a molecule left
    with nothing gets `FALLBACK_SMILES`, so the file never has an empty
    cell. `metric_dedup`: drop repeats of one metric identity before the cut
    to `topn` (`dedup_by_metric_key`); off = every submission up to v37."""
    rows = []
    for molecule_id in dict.fromkeys(molecule_ids):
        smiles = [
            smiles_lookup[key]
            for key in ranked_keys_by_molecule.get(molecule_id, [])
            if key in smiles_lookup
        ]
        if metric_dedup:
            smiles = dedup_by_metric_key(smiles)
        smiles = smiles[:topn]
        rows.append({"molecule_id": molecule_id, "smiles": ";".join(smiles or [FALLBACK_SMILES])})
    return pd.DataFrame(rows, columns=["molecule_id", "smiles"])


def build_channel1_submission(
    train_path: Path,
    test_path: Path,
    ppm_window: float = 8.5,
    topn: int = config.TOPN,
    log=print,
) -> pd.DataFrame:
    """End to end: read the test, build a reference library from only the
    train rows some test spectrum's ppm window can reach
    (`candidates.reachable_row_mask`, result-preserving), rank with the
    entropy arm of `channel1.predict_channel1` (the arm the Channel 1 gate
    chose), pad to `topn` by nearest mass and format."""
    test_df = pd.read_parquet(test_path)
    log(f"test: {len(test_df):,} spectra, {test_df['molecule_id'].nunique():,} molecules")

    meta = data.load_metadata(train_path)
    train_mass = features.neutral_mass(meta["precursor_mz"].to_numpy(), meta["adduct"].to_numpy())
    test_mass = features.neutral_mass(test_df["precursor_mz"].to_numpy(), test_df["adduct"].to_numpy())

    valid_positions = np.flatnonzero(~np.isnan(train_mass))
    order = valid_positions[np.argsort(train_mass[valid_positions], kind="stable")]
    reachable = candidates.reachable_row_mask(train_mass[order], test_mass, ppm_window)
    positions = order[reachable]
    log(f"train: {len(meta):,} rows, {len(positions):,} reachable from the test windows")

    library_df = data.load_rows_by_position(train_path, positions)
    library = candidates.build_reference_library(library_df, entropy_weight=True)
    del library_df

    ranked = channel1.predict_channel1(test_df, library, ppm_window=ppm_window, entropy_weight=True)
    log(f"channel 1 found candidates for {len(ranked):,} molecules")

    structure_table = structure_mass_table(meta)
    masses = molecule_masses(test_df)
    ranked_keys = {
        molecule_id: pad_with_nearest_mass(
            [key for key, _score in ranked.get(molecule_id, [])],
            masses.get(molecule_id, np.nan),
            structure_table,
            topn,
        )
        for molecule_id in test_df["molecule_id"].unique()
    }
    smiles_lookup = channel1.inchikey14_to_smiles(meta)
    return format_submission(test_df["molecule_id"], ranked_keys, smiles_lookup, topn)


def build_channel2_submission(
    train_path: Path,
    test_path: Path,
    pool_dir: Path,
    params: channel2.Channel2Params | None = None,
    ppm_window: float = 8.5,
    topn: int = config.TOPN,
    log=print,
    fpnet_checkpoint: Path | None = None,
    fpnet_fp_name: str = pool_mod.FPNET_FP_FILE,
    fpnet_views: list | None = None,
    ranker_path: Path | None = None,
    mist_checkpoint: Path | None = None,
    mist_dir: Path | None = None,
    held_out: frozenset = frozenset(),
    simlib_path: Path | list | None = None,
    pubchem_dir: Path | None = None,
    pubchem_params=None,
    pubchem_workers: int = 4,
    metric_dedup: bool = False,
    popularity_path: Path | None = None,
    pubchem_pop_path: Path | None = None,
    diagnostics: dict | None = None,
    propagation=None,
) -> pd.DataFrame:
    """Channel 1 + Channel 2 (Channel 2 spec, Section 3.2): the same Channel 1
    steps as `build_channel1_submission`, then pool candidates (plus every
    Channel 1 hit) ranked by `channel2.rank_evidence` with
    `channel2.SHIPPED_PARAMS` unless `params` is given, padded by nearest
    mass and formatted. With `params.v > 0` the FPNet term is added (FPNet
    spec, Section 5): the weights in `fpnet_checkpoint` are required -- a
    missing file is an error, never a silent fall-back to Channel 2 alone.
    `fpnet_fp_name` picks the pool fingerprint file matching the weights'
    bit selection (`fp_public.npy` for the public reference weights). `fpnet_views` lists
    `(checkpoint, "single" | "merged")` pairs whose molecule logits are averaged (all must share
    one bit set); `fpnet_checkpoint` alone means one "single" view. `ranker_path`: a trained
    ranker (sub-project C) orders the ungated candidates instead of the formula (a list of paths = a seed bag,
    scores averaged; an evidence model also switches on the pinned ordering; a libagg model orders every
    candidate by its score, no gate); a given path that
    does not exist is an error, never a silent fall-back to the formula. `mist_checkpoint`: FRIGID's
    MIST encoder, averaged with FPNet in the formula (MIST spec); its pool assets are read from
    `mist_dir` (default `pool_dir`); a given path that does not exist is an error. `held_out`
    (diagnostics only, never in a submission): inchikey14s treated as unseen -- their train rows leave
    the library, analog index and padding table, and their train-only pool rows are excluded (the
    Class-2 condition of `scripts/build_ranker_dataset.py`). `simlib_path`: the ISDB simulated library
    (`src.simlib`; a list of paths = several libraries, e.g. [M+H]+ and [M-H]-, `simlib.load`), required
    when `params.u > 0`, `params.ranker_u > 0` (the gate-free ranker's ISDB term) or the ranker has ISDB features
    -- never a silent fall-back without it. `pubchem_dir`: the PubChem tier
    (`scripts/build_pubchem_tier.py`); PubChem-only structures ranked by FPNet enter each ungated molecule's list at
    the fixed slots of `pubchem_params` (`src.pubchem_channel`, default `PubChemParams()`); needs FPNet weights
    that carry their bit selection, and RDKit.`metric_dedup`: the final list drops repeats of one metric identity (`dedup_by_metric_key`) and
    refills from `DEDUP_SPARE` extra ranked candidates; needs RDKit at the grader's pinned version.
    `popularity_path`: the pool's PubChem counts (`src.popularity`), required when `params.ranker_pop > 0`.
    `pubchem_pop_path`: the tier's row-aligned popularity (tier_pop.npy, `scripts/build_tier_popularity.py`), required
    when `pubchem_params.pop_weight > 0`. `diagnostics`: if given, filled per molecule by `channel2.predict_channel2`
    (FRIGID's selector, `src.frigid_stage`); the submission does not change. `propagation`: a
    `src.propagation.PropagationParams`, the test-to-test second pass over the gate-free ranker's lists (sheet
    2026-10-28), applied before the PubChem channel; None = off.
    """
    params = params or channel2.SHIPPED_PARAMS
    if mist_checkpoint is not None and not Path(mist_checkpoint).exists():
        raise FileNotFoundError(mist_checkpoint)
    simlib_paths = [simlib_path] if isinstance(simlib_path, (str, Path)) else list(simlib_path or [])
    ranker_model = None
    if ranker_path is not None:
        from src import ranker  # lightgbm only when a ranker is shipped

        if isinstance(ranker_path, (list, tuple)):  # seed bag (evidence ranker): scores averaged
            ranker_model = ranker.load_bag(ranker_path)
            names = ", ".join(Path(p).name for p in ranker_path)
        else:
            ranker_model = ranker.load(ranker_path)
            names = Path(ranker_path).name
        log(f"ranker: {names}, {ranker_model.num_trees()} trees")
    needs_isdb = bool(params.u or params.ranker_u) or (ranker_model is not None and ranker.uses_isdb(ranker_model))
    if needs_isdb and (not simlib_paths or not all(Path(p).exists() for p in simlib_paths)):
        raise FileNotFoundError(f"params.u = {params.u} / ranker_u = {params.ranker_u} / a ranker with ISDB features "
                                f"needs the ISDB library; got {simlib_path}")
    pop_table = None
    if params.ranker_pop:
        if popularity_path is None or not Path(popularity_path).exists():
            raise FileNotFoundError(f"params.ranker_pop = {params.ranker_pop} needs the popularity table; got "
                                    f"{popularity_path}")
        from src import popularity

        pop_table = popularity.load(popularity_path)
        log(f"popularity: {len(pop_table):,} documented structures, ranker_pop = {params.ranker_pop}")
    test_df = pd.read_parquet(test_path)
    log(f"test: {len(test_df):,} spectra, {test_df['molecule_id'].nunique():,} molecules")

    meta = data.load_metadata(train_path)
    if held_out:
        meta = meta.loc[~meta["inchikey14"].isin(set(held_out))]
    train_mass = features.neutral_mass(meta["precursor_mz"].to_numpy(), meta["adduct"].to_numpy())
    test_mass = features.neutral_mass(test_df["precursor_mz"].to_numpy(), test_df["adduct"].to_numpy())
    valid_positions = np.flatnonzero(~np.isnan(train_mass))
    order = valid_positions[np.argsort(train_mass[valid_positions], kind="stable")]
    positions = meta.index.to_numpy()[order[candidates.reachable_row_mask(train_mass[order], test_mass, ppm_window)]]
    library_df = data.load_rows_by_position(train_path, positions)
    library = candidates.build_reference_library(library_df, entropy_weight=True)
    del library_df
    lib_details = None
    gate_free = False
    if ranker_model is not None:
        from src import ranker as ranker_mod  # lightgbm only on the ranker path

        gate_free = ranker_mod.uses_libagg(ranker_model)
    if gate_free:
        lib_details = channel1.predict_channel1_detail(test_df, library, ppm_window=ppm_window)
        lib_predictions = channel1.detail_to_predictions(lib_details)
    else:
        lib_predictions = channel1.predict_channel1(test_df, library, ppm_window=ppm_window, entropy_weight=True)
    del library
    log(f"channel 1 done: {len(lib_predictions):,} molecules with library candidates")

    pool = pool_mod.load_pool(pool_dir)
    rep_df = data.load_rows_by_position(train_path, analogs.representative_rows(meta))
    index = analogs.build_analog_index(rep_df, pool)
    del rep_df
    log(f"pool {len(pool.inchikey14):,} structures; analog index {len(index.inchikey14):,}")
    mist_scorer = None
    if mist_checkpoint is not None:
        from src import mist_view  # torch + RDKit only on the MIST path

        mist_scorer = mist_view.MistScorer.load(mist_checkpoint, mist_dir or pool_dir, len(pool.inchikey14))
        log(f"mist: {Path(mist_checkpoint).name}")

    fp_logits = fp_packed = first_bits = None
    view_logits = {}
    if params.v:
        views = list(fpnet_views or ([] if fpnet_checkpoint is None else [(fpnet_checkpoint, "single")]))
        if not views or any(not Path(path).exists() for path, _view in views):
            raise FileNotFoundError(f"params.v = {params.v} needs FPNet weights; got {views}")
        import torch  # only the FPNet path needs torch

        from src import fpnet

        fp_packed = pool_mod.load_fpnet_fingerprints(pool_dir, name=fpnet_fp_name)
        per_view = []
        for i, (path, view) in enumerate(views):
            model, bits = fpnet.load_checkpoint(path, "cuda" if torch.cuda.is_available() else "cpu")
            fpnet.check_compatible(model, fp_packed)
            # same count is not enough: averaging logits needs the same bit selection (public
            # checkpoints carry no `bits` and may only be combined with each other)
            if i == 0:
                first_bits = bits
            elif (bits is None) != (first_bits is None) or (bits is not None and not np.array_equal(bits, first_bits)):
                raise ValueError(f"FPNet views predict different bit selections: {path}")
            per_view.append(fpnet.molecule_logits(model, test_df, view))
            view_logits[view] = per_view[-1]
            log(f"fpnet view {view}: {Path(path).name}")
        fp_logits = {}
        for molecule_id in per_view[0]:
            found = [out[molecule_id] for out in per_view if out.get(molecule_id) is not None]
            fp_logits[molecule_id] = np.mean(found, axis=0) if found else None
        log(f"fpnet: logits for {sum(v is not None for v in fp_logits.values()):,} molecules")
    exclude = frozenset()
    if held_out:
        from src import class2eval  # class2eval imports this module: import here, not at the top

        exclude = class2eval.pool_exclusions(set(held_out), pool)
    library_sim = None
    if needs_isdb:
        from src import simlib

        library_sim = simlib.load(simlib_paths)
        log(f"isdb library: {len(library_sim):,} structures, u = {params.u}, ranker_u = {params.ranker_u}")
    ranked = channel2.predict_channel2(test_df, pool, index, lib_predictions, params, exclude=exclude, fp_logits=fp_logits,
                                       fp_packed=fp_packed, model=ranker_model, mist_scorer=mist_scorer,
                                       fp_view_logits=view_logits or None,
                                       lib_details=lib_details, simlib=library_sim, popularity=pop_table,
                                       diagnostics=diagnostics, propagation=propagation, log=log)
    log(f"channel 2 done with {params}")
    masses = molecule_masses(test_df)
    keep = topn + DEDUP_SPARE if metric_dedup else topn  # spare candidates refill the slots the de-duplication frees
    pubchem_smiles, pubchem_only = {}, False
    if pubchem_dir is not None:
        from src import pubchem_channel  # RDKit only on this path

        if fp_logits is None or first_bits is None:
            raise ValueError("the PubChem channel needs FPNet logits from weights that carry their bit selection")
        pc_params = pubchem_params or pubchem_channel.PubChemParams()
        lib_max = {m: max((score for _key, score in hits), default=0.0) for m, hits in lib_predictions.items()}
        tasks, pool_best = [], {}
        for molecule_id, z in fp_logits.items():
            mass = masses.get(molecule_id, np.nan)
            if z is None or np.isnan(mass) or (not pc_params.only and lib_max.get(molecule_id, 0.0) >= pc_params.lib_tau):
                continue
            rows = pool_mod.window(pool, mass, pc_params.ppm_window, exclude)
            pool_best[molecule_id] = float(pool_mod.fp_dot(fp_packed[rows], z).max()) if len(rows) else float("nan")
            tasks.append((molecule_id, mass, z, frozenset(ranked.get(molecule_id, [])[:topn])))
        lists = pubchem_channel.pubchem_lists(tasks, pubchem_dir, first_bits, pc_params, pubchem_workers, log,
                                              pubchem_pop_path)
        ranked, pubchem_smiles, stats = pubchem_channel.apply_channel(ranked, lists, lib_max, pool_best, pc_params, keep)
        log(f"pubchem channel done with {pc_params}: {stats}")
        pubchem_only = pc_params.only

    structure_table = structure_mass_table(meta)
    ranked_keys = {
        molecule_id: pad_with_nearest_mass(
            ranked.get(molecule_id, []), masses.get(molecule_id, np.nan), structure_table, keep
        )
        for molecule_id in test_df["molecule_id"].unique()
    }
    if pubchem_only:  # diagnostic probe: no padding with train structures, the list is PubChem-only or empty
        ranked_keys = {molecule_id: list(ranked.get(molecule_id, []))[:keep] for molecule_id in ranked_keys}
    # Train's own SMILES win over the pool's for shared keys: the pool keeps COCONUT's
    # form, and the metric's tautomer canonicalization maps the two forms to different
    # keys for 0.7% of the 26,262 train structures also in COCONUT (2,000-sample check).
    smiles_lookup = dict(pubchem_smiles)
    smiles_lookup.update(zip(pool.inchikey14, pool.smiles))
    smiles_lookup.update(channel1.inchikey14_to_smiles(meta))
    return format_submission(test_df["molecule_id"], ranked_keys, smiles_lookup, topn, metric_dedup=metric_dedup)
