"""Tier-simulation harness (spec Section 4.2).

Labels held-out molecules into simulated novelty tiers so Channel
evaluations can report MRR@25 per tier, not only pooled, mirroring the
real competition's Class 1/2/3 split. Prototyped against real data in
notebooks/02_channel1_library_match.ipynb before graduating here
(structuring-ml-projects skill's graduation rule).

Candidate pool: callers pass the COCONUT `inchikey14` set as
`candidate_pool_inchikeys` (PubChem is deferred). Tier 3-sim is then
"single-library and not in COCONUT", reached naturally;
`forced_tier3_fraction` remains as an optional knob (default 0.0).

AMENDMENT 2026-09-21 (see the Channel 1 plan's amendment): Channel 1 itself
only evaluates tier1_sim vs. no reference — tier2_sim/tier3_sim and the
candidate-pool choice belong to the later database-retrieval channel. This
module still builds all three tiers because it is a reusable component, but
Channel 1's own evaluation does not consume the tier2_sim/tier3_sim split.
"""
import numpy as np
import pandas as pd

from src import config


def label_tiers(
    train_df: pd.DataFrame,
    held_out_inchikeys: set[str],
    candidate_pool_inchikeys: set[str],
    forced_tier3_fraction: float = 0.0,
    random_state: int = config.RANDOM_STATE,
) -> dict[str, str]:
    """Label each `inchikey14` in `held_out_inchikeys` into one of
    `"tier1_sim"`, `"tier2_sim"`, `"tier3_sim"` (spec Section 4.2):

    - tier1_sim: the structure was measured by more than one `ingest_lib`
      in `train_df` — one library's spectra can be reserved as "library"
      reference while another library's spectra are held out as "query",
      simulating "already has public reference spectra" (Class 1).
    - tier2_sim: single-library structure, present in
      `candidate_pool_inchikeys` — reachable by retrieval but not by
      direct library match (Class 2).
    - tier3_sim: not in `candidate_pool_inchikeys` (naturally, or via
      `forced_tier3_fraction` deliberately reassigning a random subset of
      otherwise-tier2_sim molecules) — simulates "not in PubChem" (Class 3).

    `forced_tier3_fraction` never reassigns tier1_sim molecules: a
    structure with public reference spectra is definitionally a known
    structure, so forcing it into "not in any database" would
    misrepresent the real Class 1/3 relationship.
    """
    lib_counts = train_df.groupby("inchikey14")["ingest_lib"].nunique()

    forced_tier3: set[str] = set()
    if forced_tier3_fraction > 0:
        eligible = sorted(
            key
            for key in held_out_inchikeys
            if key in candidate_pool_inchikeys and lib_counts.get(key, 0) <= 1
        )
        n_force = int(round(forced_tier3_fraction * len(eligible)))
        if n_force > 0:
            rng = np.random.default_rng(random_state)
            chosen = rng.choice(np.array(eligible, dtype=object), size=n_force, replace=False)
            forced_tier3 = set(chosen)

    tiers = {}
    for key in held_out_inchikeys:
        if key in forced_tier3:
            tiers[key] = "tier3_sim"
        elif lib_counts.get(key, 0) > 1:
            tiers[key] = "tier1_sim"
        elif key in candidate_pool_inchikeys:
            tiers[key] = "tier2_sim"
        else:
            tiers[key] = "tier3_sim"
    return tiers


def build_library_pool_mask(
    train_df: pd.DataFrame,
    fold_train_mask: pd.Series,
    tiers: dict[str, str],
    random_state: int = config.RANDOM_STATE,
) -> pd.Series:
    """The "library" side of a tier-simulation evaluation: `fold_train_mask`
    plus, for each tier1_sim held-out molecule, exactly one of its
    `ingest_lib`s' rows (chosen deterministically via `random_state`),
    simulating "this structure already has public reference spectra
    elsewhere" while leaving its other library's rows free to be scored
    as a query in `build_query_rows`. Prototyped in
    notebooks/02_channel1_library_match.ipynb before graduating here.

    **Performance note (2026-09-22 fix):** the original version re-filtered
    the full `train_df` (`train_df["inchikey14"] == inchikey14`) once per
    tier1_sim molecule -- O(molecules * len(train_df)), the same bug class
    that caused a 99-minute Task 9 runaway in `dedup.find_tier1_reference_overlap`
    the same day. This version restricts to tier1_sim rows once, then groups
    once, so each molecule's rows are a O(1) dict lookup.
    """
    rng = np.random.default_rng(random_state)
    mask = fold_train_mask.copy()
    tier1_keys = sorted(k for k, tier in tiers.items() if tier == "tier1_sim")
    if not tier1_keys:
        return mask

    tier1_rows = train_df.loc[train_df["inchikey14"].isin(tier1_keys)]
    groups = tier1_rows.groupby("inchikey14")
    for inchikey14 in tier1_keys:
        group = groups.get_group(inchikey14)
        libs = sorted(group["ingest_lib"].unique())
        reference_lib = rng.choice(np.array(libs, dtype=object))
        reference_rows = group.index[group["ingest_lib"] == reference_lib]
        mask.loc[reference_rows] = True
    return mask


def build_query_rows(
    train_df: pd.DataFrame,
    tiers: dict[str, str],
    library_pool_mask: pd.Series,
) -> pd.Index:
    """Rows to use as query evidence: every row belonging to a held-out
    `inchikey14` (a key of `tiers`) that was NOT reserved into the library
    pool. For tier1_sim molecules this is their non-reserved library's
    rows; for tier2_sim/tier3_sim molecules (single-library, nothing
    reserved) this is all of their rows.
    """
    held_out_mask = train_df["inchikey14"].isin(tiers.keys())
    return train_df.index[held_out_mask & ~library_pool_mask]


def cap_rows_per_molecule(
    train_df: pd.DataFrame,
    rows: pd.Index,
    max_rows: int,
    random_state: int = config.RANDOM_STATE,
    group_col: str = "inchikey14",
) -> pd.Index:
    """At most `max_rows` of `rows` per `group_col` value, sampled without
    replacement and seeded by `random_state`; molecules with fewer rows keep
    all of them. Returns an ascending `pd.Index`.

    Two reasons Channel 1's evaluation needs this, both from the plan:

    - *Query side (Global Constraint "Match the test's spectra-per-molecule
      when judging aggregation features").* `predict_channel1` keeps the MAX
      similarity per candidate across all of a molecule's query spectra, so
      more spectra per molecule mechanically inflates MRR. The public test
      set averages ~3.03 spectra/molecule while the support cohort's raw
      query set averages ~34, which would make the gate's MRR
      un-translatable to the leaderboard.
    - *Reference side (amendment point 6, "supports a per-molecule spectra
      cap parameter").* A few real structures have 100-1,300+ spectra in one
      library; uncapped they dominate both runtime and memory without adding
      information.
    """
    if len(rows) == 0:
        return pd.Index([], dtype=np.int64)
    rng = np.random.default_rng(random_state)
    kept = []
    for _key, index in sorted(
        train_df.loc[rows].groupby(group_col, observed=True).groups.items()
    ):
        index = np.asarray(index)
        if len(index) > max_rows:
            index = rng.choice(index, size=max_rows, replace=False)
        kept.append(index)
    return pd.Index(np.sort(np.concatenate(kept)))
