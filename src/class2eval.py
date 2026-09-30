"""Leak-free Class-2 harness for Channel 2 (spec Section 2).

Reference definition: Class 2 = no public MS/MS spectrum, structure in
PubChem or COCONUT. Substitute: train molecules whose spectra are ALL
removed from every reference, with the truth kept in the pool only if its
pool source is COCONUT. Membership checks use Python sets (inchikey14
arrays are object dtype; np.isin on them is quadratic -- see the Task 9
incident in README).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import channel2, config, evaluate, features, submission
from src import pool as pool_mod

TUNING_LIBS = ("riken", "massbank", "mona", "msdial", "gnps")
REPORT_LIB = "enveda-np-examples"
NOISE_FLOOR = 0.0118


def report_cohort(meta: pd.DataFrame) -> list[str]:
    return sorted(set(meta.loc[meta["ingest_lib"] == REPORT_LIB, "inchikey14"]))


def tuning_cohort(meta: pd.DataFrame, n: int = 1500, seed: int = config.RANDOM_STATE) -> list[str]:
    keys = set(meta.loc[meta["ingest_lib"].isin(TUNING_LIBS), "inchikey14"]) - set(report_cohort(meta))
    keys = sorted(keys)
    if len(keys) <= n:
        return keys
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(np.array(keys, dtype=object), size=n, replace=False).tolist())


REPORT_B_LIBS = ("riken", "massbank", "msdial", "mona")


def report_b_cohort(meta: pd.DataFrame, pool, exclude, n: int = 500, seed: int = config.RANDOM_STATE) -> list[str]:
    """FPNet spec Section 1, "Report B": rarely studied structures -- measured
    by exactly one library across all of train, that library one of
    REPORT_B_LIBS (gnps excluded for its labels), present in the pool as
    COCONUT (so the truth is a legitimate candidate), not in `exclude`
    (tuning and report-A keys). `n` drawn once, seeded; sorted."""
    per_key = meta.groupby("inchikey14", sort=True)["ingest_lib"].agg(["nunique", "first"])
    single = per_key.index[(per_key["nunique"] == 1) & per_key["first"].isin(REPORT_B_LIBS)]
    exclude = set(exclude)
    eligible = []
    for key in single:
        row = pool.row_of.get(key)
        if key not in exclude and row is not None and pool.source[row] == "coconut":
            eligible.append(key)
    if len(eligible) <= n:
        return sorted(eligible)
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(np.array(eligible, dtype=object), size=n, replace=False).tolist())


def sample_query_rows(meta: pd.DataFrame, candidate_rows: pd.Index, counts: np.ndarray | None, seed: int) -> pd.Index:
    """Per molecule among `candidate_rows` (valid adducts only): draw k from
    the test's spectra-per-molecule `counts`, keep min(k, available) rows;
    `counts=None` keeps every valid row (all spectra of the molecule)."""
    subset = meta.loc[candidate_rows]
    mass = features.neutral_mass(subset["precursor_mz"].to_numpy(), subset["adduct"].to_numpy())
    subset = subset.loc[~np.isnan(mass)]
    rng = np.random.default_rng(seed)
    kept = []
    for _key, labels in sorted(subset.groupby("inchikey14", sort=False).groups.items()):
        labels = np.asarray(labels)
        k = len(labels) if counts is None else min(int(rng.choice(counts)), len(labels))
        kept.append(rng.choice(labels, size=k, replace=False))
    return pd.Index(np.sort(np.concatenate(kept))) if kept else pd.Index([], dtype=np.int64)


def pool_exclusions(held_out: set, pool) -> frozenset:
    """Held-out truths that must NOT be candidates: anything whose pool
    source is not COCONUT (its presence would come only from train)."""
    excluded = set()
    for key in held_out:
        row = pool.row_of.get(key)
        if row is None or pool.source[row] != "coconut":
            excluded.add(key)
    return frozenset(excluded)


def check_no_leaks(lib_predictions: dict, index, held_out: set) -> dict:
    lib_leaks = sorted(mid for mid, ranked in lib_predictions.items() if any(key == mid for key, _ in ranked))
    analog_leaks = sorted({key for key in index.inchikey14 if key in held_out})
    return {"lib_leaks": lib_leaks, "analog_leaks": analog_leaks}


def reciprocal_rank_by_key(ranked: list, truth: str, k: int = config.TOPN) -> float:
    for rank, key in enumerate(ranked[:k], start=1):
        if key == truth:
            return 1.0 / rank
    return 0.0


def score_arms(evidence, lib_predictions, pool, index, params, padding_table, exclude, fp_logits=None, fp_packed=None) -> pd.DataFrame:
    """RR of the truth for each molecule under the three arms of the gate.
    `padding_table` must already exclude held-out structures (Review Focus
    1); `exclude` is applied to both the pool and the padding keys."""
    padding_table = padding_table[~padding_table["inchikey14"].isin(exclude)]
    rows = []
    for truth, ev in evidence.items():
        lib_ranked = [key for key, _ in lib_predictions.get(truth, [])]
        arms = {
            "channel1": lib_ranked,
            "mass_only": channel2.mass_only_ranking(ev, pool, exclude),
            "channel2": channel2.rank_evidence(
                ev, pool, index, dict(lib_predictions.get(truth, [])), params, exclude,
                z=(fp_logits or {}).get(truth), fp_packed=fp_packed,
            ),
        }
        for arm, ranked in arms.items():
            padded = submission.pad_with_nearest_mass(ranked, ev.target_mass, padding_table)
            rows.append({"molecule": truth, "arm": arm, "rr": reciprocal_rank_by_key(padded, truth)})
    return pd.DataFrame(rows, columns=["molecule", "arm", "rr"])


def gate(
    per_molecule: pd.DataFrame,
    candidate: str = "channel2",
    baseline: str = "channel1",
    noise_floor: float = NOISE_FLOOR,
    seed: int = config.RANDOM_STATE,
) -> dict:
    """Pre-registered rule (spec Section 2.5): 95% bootstrap CI of the
    paired per-molecule delta entirely above 0 AND mean above the noise
    floor. `per_molecule` has one rr per (molecule, arm), already averaged
    over draws."""
    wide = per_molecule.pivot_table(index="molecule", columns="arm", values="rr", aggfunc="mean")
    deltas = (wide[candidate] - wide[baseline]).to_numpy()
    ci_low, ci_high = evaluate.paired_bootstrap_ci(deltas, random_state=seed)
    mean = float(deltas.mean())
    return {"mean": mean, "ci_low": ci_low, "ci_high": ci_high, "n": len(deltas), "passed": ci_low > 0 and mean > noise_floor}


@dataclass
class PreparedMolecule:
    """Parameter-independent pieces of one molecule's Channel 2 ranking,
    computed once so a tuning grid only re-weights them (`channel2_rr`)."""

    truth_position: int
    lib: np.ndarray
    mass_error: np.ndarray
    tanimoto: np.ndarray
    analog_distance: np.ndarray
    analog_sims: np.ndarray
    fp: np.ndarray | None = None
    mist: np.ndarray | None = None
    """MIST view scores per candidate (NaN = no score), or None."""


def prepare_molecules(evidence, lib_predictions, pool, index, exclude, fp_logits=None, fp_packed=None,
                      mist_fns=None) -> list:
    """One `PreparedMolecule` per entry of `evidence` (keyed by truth
    `inchikey14`), or `None` when the truth is not among the non-excluded
    candidates (RR is then 0 under every parameter setting). Valid only when
    the padding table excludes held-out truths, as `score_arms` requires --
    padding then never changes the truth's rank."""
    prepared = []
    for truth, ev in evidence.items():
        lib_hits = dict(lib_predictions.get(truth, []))
        cand = channel2._candidates(ev, pool, exclude, lib_hits)
        keys = pool.inchikey14[cand]
        hit = np.flatnonzero(keys == truth)
        if len(hit) == 0:
            prepared.append(None)
            continue
        prepared.append(
            PreparedMolecule(
                truth_position=int(hit[0]),
                lib=np.array([lib_hits.get(key, 0.0) for key in keys]),
                mass_error=np.abs(pool.neutral_mass[cand] - ev.target_mass),
                tanimoto=pool_mod.tanimoto(pool.fingerprints[cand], index.fingerprints[ev.analog_rows]),
                analog_distance=np.abs(index.neutral_mass[ev.analog_rows] - ev.target_mass),
                analog_sims=np.clip(ev.analog_sims, 0.0, None),
                fp=channel2.fp_candidate_scores(cand, (fp_logits or {}).get(truth), fp_packed),
                mist=None if not mist_fns or truth not in mist_fns else mist_fns[truth](cand),
            )
        )
    return prepared


def channel2_rr(prepared: list, params) -> np.ndarray:
    """Truth RR@25 per prepared molecule under `params`; identical to
    `score_arms`' channel2 arm (pinned by tests/test_class2eval.py)."""
    out = np.zeros(len(prepared))
    for i, mol in enumerate(prepared):
        if mol is None:
            continue
        inside = np.flatnonzero(mol.analog_distance <= params.analog_window_da)[: params.n_analog]
        if len(inside):
            weights = mol.analog_sims[inside] ** params.sim_power
            analog = (mol.tanimoto[:, inside] * weights[None, :]).max(axis=1)
        else:
            analog = np.zeros(len(mol.lib))
        fp_z = channel2.fp_term_z(mol.fp, mol.mist)
        score = channel2.combined_score(mol.lib, analog, params, fp_z)
        order = np.lexsort((mol.mass_error, -score))
        rank = int(np.flatnonzero(order == mol.truth_position)[0]) + 1
        out[i] = 1.0 / rank if rank <= config.TOPN else 0.0
    return out


def class1_split(meta: pd.DataFrame, keys) -> tuple[list[str], pd.Index, np.ndarray]:
    """Class-1 condition for tuning molecules (added after the first gate
    run, where a Class-2-only tuning cohort pushed w up unchecked): each
    molecule is queried from its tuning library with the most rows (ties:
    alphabetical); only that library's rows of that molecule leave the
    references, so its other libraries' spectra stay findable by Channel 1.
    Molecules measured by a single library have no Class-1 reference and are
    dropped. Returns (kept keys, query row labels, keep_ref mask over meta)."""
    subset = meta.loc[meta["inchikey14"].isin(set(keys)), ["inchikey14", "ingest_lib"]]
    kept, query_labels = [], []
    for key, rows in sorted(subset.groupby("inchikey14", sort=False)):
        if rows["ingest_lib"].nunique() < 2:
            continue
        tuning_rows = rows[rows["ingest_lib"].isin(TUNING_LIBS)]
        if tuning_rows.empty:
            continue
        per_lib = tuning_rows["ingest_lib"].value_counts()
        query_lib = sorted(per_lib[per_lib == per_lib.max()].index)[0]
        kept.append(key)
        query_labels.extend(rows.index[rows["ingest_lib"] == query_lib])
    query_rows = pd.Index(np.sort(np.asarray(query_labels, dtype=np.int64)))
    keep_ref = np.ones(len(meta), dtype=bool)
    keep_ref[meta.index.get_indexer(query_rows)] = False
    return kept, query_rows, keep_ref


def dedup_class1_references(
    meta: pd.DataFrame,
    keys,
    query_rows: pd.Index,
    keep_ref: np.ndarray,
    load_spectra,
    max_rows_per_side: int = 100,
    seed: int = config.RANDOM_STATE,
) -> tuple[list[str], pd.Index, np.ndarray, dict]:
    """Test-like version of `class1_split`'s condition (third gate run
    diagnosis: 76% of its true Channel 1 matches scored >= 0.95, vs 1.8% on
    np-examples, because ~half the cross-library references are the same
    measurement re-uploaded). Removes from the references every same-molecule
    row that `dedup.is_near_duplicate` (metric-free) flags against any of the
    molecule's query rows; molecules left without a reference are dropped.

    Hub molecules are capped at `max_rows_per_side` query and reference rows
    (random, seeded); rows beyond the cap leave the query pool / references,
    so every reference that stays was actually checked. Spectra too short for
    the rule (inconclusive) stay as references and are counted.
    `load_spectra(row_labels)` returns `ms2_mzs`/`ms2_normalized_intensities`
    indexed by those labels. Returns (kept keys, query rows, keep_ref, stats)."""
    from src import dedup

    rng = np.random.default_rng(seed)
    keep_ref = keep_ref.copy()
    positions = pd.Series(np.arange(len(meta)), index=meta.index)
    query_groups = meta.loc[query_rows].groupby("inchikey14").groups
    ref_groups = meta.loc[keep_ref & meta["inchikey14"].isin(set(keys)).to_numpy()].groupby("inchikey14").groups

    def capped(labels):
        labels = np.asarray(labels)
        return labels if len(labels) <= max_rows_per_side else np.sort(rng.choice(labels, max_rows_per_side, replace=False))

    plan = {}
    for key in sorted(keys):
        q, r = query_groups.get(key), ref_groups.get(key)
        if q is None or r is None:
            continue
        q_kept, r_kept = capped(q), capped(r)
        keep_ref[positions[np.setdiff1d(np.asarray(r), r_kept)].to_numpy()] = False
        plan[key] = (q_kept, r_kept)

    all_rows = np.concatenate([np.concatenate(pair) for pair in plan.values()]) if plan else np.array([], dtype=np.int64)
    spectra = load_spectra(pd.Index(np.unique(all_rows)))
    peaks = {label: (row["ms2_mzs"], row["ms2_normalized_intensities"]) for label, row in spectra.iterrows()}

    kept, kept_query = [], []
    stats = {"references_checked": 0, "duplicates_removed": 0, "inconclusive_kept": 0, "molecules_dropped": 0}
    for key, (q_kept, r_kept) in plan.items():
        survivors = 0
        for ref in r_kept:
            stats["references_checked"] += 1
            verdicts = [dedup.is_near_duplicate(*peaks[qry], *peaks[ref]) for qry in q_kept]
            if any(v is True for v in verdicts):
                keep_ref[positions[ref]] = False
                stats["duplicates_removed"] += 1
                continue
            stats["inconclusive_kept"] += all(v is None for v in verdicts)
            survivors += 1
        if survivors:
            kept.append(key)
            kept_query.extend(q_kept)
        else:
            stats["molecules_dropped"] += 1
    return kept, pd.Index(np.sort(np.asarray(kept_query, dtype=np.int64))), keep_ref, stats


def channel1_rr(evidence: dict, lib_predictions: dict) -> np.ndarray:
    """Truth RR@25 of the Channel 1 ranking alone, in `evidence` order (the
    same order as `prepare_molecules`/`channel2_rr`), without padding --
    the like-for-like baseline for the tuning grid."""
    return np.array(
        [reciprocal_rank_by_key([key for key, _ in lib_predictions.get(truth, [])], truth) for truth in evidence]
    )


TANIMOTO_BINS = (0.5, 0.7, 0.85)
STRATUM_LABELS = np.array(["<0.5", "0.5-0.7", "0.7-0.85", ">=0.85"], dtype=object)


def max_tanimoto_to(query_fps: np.ndarray, reference_fps: np.ndarray, chunk: int = 20000, batch: int = 8) -> np.ndarray:
    """Each query's highest Tanimoto to any reference fingerprint (packed
    Morgan-2048), in bounded memory: `batch` queries x `chunk` references."""
    best = np.zeros(len(query_fps))
    for q in range(0, len(query_fps), batch):
        for r in range(0, len(reference_fps), chunk):
            sims = pool_mod.tanimoto(np.asarray(query_fps[q:q + batch]), np.asarray(reference_fps[r:r + chunk]))
            best[q:q + batch] = np.maximum(best[q:q + batch], sims.max(axis=1))
    return best


def tanimoto_stratum(values) -> np.ndarray:
    return STRATUM_LABELS[np.digitize(np.asarray(values, dtype=np.float64), TANIMOTO_BINS)]


def choose_v(class2_rr: dict, class1_delta: dict, floor: float = -0.005, seed: int = config.RANDOM_STATE) -> float:
    """FPNet spec Section 4 rules 1-3: admissible = Class-1 delta >= floor;
    best = highest mean Class-2 RR; return the smallest admissible v whose
    paired (per-molecule) 95% CI of (v - best) is not entirely below 0.
    v = 0 wins whenever FPNet adds nothing significant (rule 4: B negative)."""
    admissible = sorted(v for v in class2_rr if class1_delta[v] >= floor)
    best = max(admissible, key=lambda v: (float(np.mean(class2_rr[v])), -v))
    for v in admissible:
        _low, high = evaluate.paired_bootstrap_ci(np.asarray(class2_rr[v]) - np.asarray(class2_rr[best]), random_state=seed)
        if v == best or high >= 0:
            return v
    return best
