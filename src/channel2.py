"""Channel 2: candidate retrieval from the pool + analog propagation
(Channel 2 spec, Section 1). score = lib + w * max_a Tanimoto(c, a) *
sim(query, a) ** sim_power, ties broken by smaller mass error. Source: the
top-1 public solution's analog channel (RESOURCES.md); every parameter is
re-validated on the tuning cohort (notebooks/03_channel2_analogs.ipynb).

Confidence gate (`gate_tau`, top-1's "confidence gating"): candidates whose
Channel 1 library score is >= gate_tau go first, ordered by that score alone,
so analog evidence cannot override a confident library match. Added after
the first gate run showed w = 4 dropping Class-1 MRR@25 from 0.911 to 0.819.
The default (inf) disables it.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import analogs, features, similarity
from src import pool as pool_mod
from src.analogs import AnalogIndex
from src.pool import CandidatePool


@dataclass(frozen=True)
class Channel2Params:
    ppm_window: float = 8.5
    analog_window_da: float = 200.0
    n_analog: int = 100
    sim_power: float = 4.0
    w: float = 1.0
    tolerance: float = 0.01
    gate_tau: float = float("inf")
    v: float = 0.0
    fp_max_lib: float = float("inf")
    """The FPNet term is dropped for a molecule whose best library score reaches this (LB probe P4)."""
    u: float = 0.0
    """Weight of the ISDB simulated-library term (`src.simlib`); 0 = off (shipped)."""
    ranker_u: float = 0.0
    """Gate-free ranker only: order by z(ranker score) + ranker_u * z(ISDB similarity) (`simlib.zscore`); 0 = off."""
    ranker_pop: float = 0.0
    """Gate-free ranker only: + ranker_pop * PubChem popularity (`src.popularity`) on z(ranker score) (plus the ISDB
    term when ranker_u > 0); 0 = off (popularity sheet 2026-10-17)."""


SHIPPED_PARAMS = Channel2Params(analog_window_da=200.0, n_analog=100, sim_power=1.0, w=16.0, gate_tau=0.8, v=4.0)
"""The configuration sent to Kaggle. Channel 2 part: EXPLORATORY third-run choice (README, Channel 2;
report cohort Class 1 0.911 -> 0.860, shipped on an expected-value argument the user approved).
v = 4 with the public FPNet weights (prvsiyan/casmi26-fp-models-v2 fp_single_s2.pt, CC0; bits CC BY 4.0):
LB-selected (v = 0 / 0.5 / 1 / 2 / 4 -> 0.245 / 0.276 / 0.284 / 0.298 / 0.303, 2026-09-26) although the local report gate failed -- the harness is known
not to predict the LB for this term (plan 2026-09-26). Needs the FPNet checkpoint; see submission.py."""

GATE_BONUS = 1e6
"""Added to gated candidates' scores; larger than any lib + w * analog."""


ZERO_SHIFT_DA = 0.01  # analog at the target's own mass (gate-free ranker, tan_zero_shift)


def standardize(x: np.ndarray) -> np.ndarray:
    """(x - mean) / sd within one molecule's candidates; zeros when there is
    one candidate or no spread (FPNet spec, Section 3)."""
    x = np.asarray(x, dtype=np.float64)
    sd = x.std() if len(x) > 1 else 0.0
    return (x - x.mean()) / sd if sd > 1e-9 else np.zeros(len(x))


def fp_term_z(fp: np.ndarray | None, mist: np.ndarray | None) -> np.ndarray | None:
    """The FPNet term's z (MIST spec, Section 4.3): today's standardize(fp) when MIST has no score;
    otherwise the mean of z_FPNet and z_MIST on candidates MIST scored (z_MIST standardized over
    those candidates only), z_FPNet elsewhere; MIST alone (0 elsewhere) when FPNet is missing."""
    fp_z = None if fp is None else standardize(fp)
    if mist is None:
        return fp_z
    mist = np.asarray(mist, dtype=np.float64)
    scored = ~np.isnan(mist)
    if not scored.any():
        return fp_z
    mist_z = np.zeros(len(mist))
    mist_z[scored] = standardize(mist[scored])
    if fp_z is None:
        return mist_z
    return np.where(scored, (fp_z + mist_z) / 2.0, fp_z)


def combined_score(lib: np.ndarray, analog: np.ndarray, params: Channel2Params, fp_z: np.ndarray | None = None,
                   sim_term: np.ndarray | None = None) -> np.ndarray:
    """lib + w * analog (+ v * fp_z unless the best lib reaches fp_max_lib) (+ u * sim_term, the ISDB
    library term), except candidates with lib >= gate_tau, which score GATE_BONUS + lib (above every
    ungated candidate, ordered by lib)."""
    score = lib + params.w * analog
    if fp_z is not None and params.v and (len(lib) == 0 or lib.max() < params.fp_max_lib):
        score = score + params.v * fp_z
    if sim_term is not None and params.u:
        score = score + params.u * sim_term
    return np.where(lib >= params.gate_tau, GATE_BONUS + lib, score)


def fp_candidate_scores(cand: np.ndarray, z, fp_packed) -> np.ndarray | None:
    """Raw FPNet `f · z` per candidate, or None without logits / fingerprints."""
    if z is None or fp_packed is None:
        return None
    return pool_mod.fp_dot(fp_packed[cand], z)


@dataclass
class MoleculeEvidence:
    target_mass: float
    candidates: np.ndarray
    analog_rows: np.ndarray
    analog_sims: np.ndarray


def _clean_spectra(molecule_rows: pd.DataFrame) -> list:
    spectra = []
    for mz, intensity, precursor in zip(
        molecule_rows["ms2_mzs"], molecule_rows["ms2_normalized_intensities"], molecule_rows["precursor_mz"]
    ):
        clean_mz, clean_probs = similarity.clean_spectrum(mz, intensity, precursor_mz=precursor, entropy_weight=True)
        if len(clean_mz):
            spectra.append((clean_mz, clean_probs))
    return spectra


def gather_evidence(
    molecule_rows: pd.DataFrame, pool: CandidatePool, index: AnalogIndex, params: Channel2Params
) -> MoleculeEvidence:
    """Everything the ranking needs for one molecule, computed once so the
    tuning grid can re-score it cheaply (`rank_evidence`)."""
    masses = features.neutral_mass(molecule_rows["precursor_mz"].to_numpy(), molecule_rows["adduct"].to_numpy())
    valid = ~np.isnan(masses)
    empty = np.empty(0, dtype=np.int64)
    if not valid.any():
        return MoleculeEvidence(np.nan, empty, empty, np.empty(0))
    target = float(np.median(masses[valid]))
    rows, sims = analogs.molecule_analogs(
        index,
        _clean_spectra(molecule_rows.loc[valid]),
        target,
        window_da=params.analog_window_da,
        n_analog=params.n_analog,
        tolerance=params.tolerance,
    )
    return MoleculeEvidence(target, pool_mod.window(pool, target, params.ppm_window), rows, sims)


def analog_scores(candidate_fps, analog_fps, analog_sims, sim_power: float) -> np.ndarray:
    if len(candidate_fps) == 0 or len(analog_sims) == 0:
        return np.zeros(len(candidate_fps))
    weights = np.clip(np.asarray(analog_sims, dtype=np.float64), 0.0, None) ** sim_power
    return (pool_mod.tanimoto(candidate_fps, analog_fps) * weights[None, :]).max(axis=1)


def _restrict_analogs(evidence: MoleculeEvidence, index: AnalogIndex, params: Channel2Params):
    """Evidence is gathered with the widest window / most analogs; a
    narrower configuration keeps the ones inside its window, best first."""
    rows, sims = evidence.analog_rows, evidence.analog_sims
    inside = np.abs(index.neutral_mass[rows] - evidence.target_mass) <= params.analog_window_da
    return rows[inside][: params.n_analog], sims[inside][: params.n_analog]


def _candidates(evidence: MoleculeEvidence, pool: CandidatePool, exclude: frozenset, lib_hits=()) -> np.ndarray:
    """Pool rows in the ppm window, plus every Channel 1 library hit that is in
    the pool even when it falls outside the window -- Channel 1 matches
    measured masses to measured masses, so an imprecise precursor label (e.g.
    2-decimal riken rows) can put the true structure's exact mass beyond
    ±ppm_window; the first gate run lost 0.056 Class-1 MRR@25 this way."""
    cand = evidence.candidates
    extra = [pool.row_of[key] for key in lib_hits if key in pool.row_of]
    if extra:
        cand = np.union1d(cand, np.asarray(extra, dtype=np.int64))
    if exclude and len(cand):
        keep = np.fromiter((key not in exclude for key in pool.inchikey14[cand]), dtype=bool, count=len(cand))
        cand = cand[keep]
    return cand


@dataclass
class CandidateArrays:
    """Per-candidate inputs of one molecule's ranking, shared by the model path of
    `rank_evidence` and the ranker dataset builder (sub-project C spec, Section 4.4)."""

    keys: np.ndarray
    lib: np.ndarray
    tanimoto: np.ndarray
    """(n_candidates, n_analogs): Tanimoto to the analogs kept by `_restrict_analogs`."""
    analog_sims: np.ndarray
    """Spectral similarity of each kept analog to the query, clipped at 0."""
    fp: np.ndarray | None
    """Raw FPNet `f . z` per candidate, or None without logits."""
    mass_error: np.ndarray
    """|candidate neutral mass - target mass| in Da."""
    evidence: dict | None = None
    """Evidence-ranker columns (`src.evidence.evidence_columns`), only when asked for."""
    libagg: dict | None = None
    """Gate-free ranker inputs: {"per_spectrum": (n, n_q), "same_adduct": (n,), "tan_zero_shift": (n,)}."""
    ev2: dict | None = None
    """Second evidence block (`src.evidence2.ev2_columns`), only when asked for."""
    isdb: np.ndarray | None = None
    """Uncentred ISDB similarity per candidate (NaN = uncovered), only when asked for."""


def candidate_arrays(
    evidence: MoleculeEvidence,
    pool: CandidatePool,
    index: AnalogIndex,
    lib_hits: dict,
    params: Channel2Params,
    exclude: frozenset = frozenset(),
    z=None,
    fp_packed=None,
    z_views: dict | None = None,
    query_rows=None,
    with_evidence: bool = False,
    lib_detail=None,
    with_libagg: bool = False,
    isdb_sims_fn=None,
    with_ev2: bool = False,
) -> CandidateArrays:
    """`with_evidence`: also the evidence-ranker columns, from the molecule's `query_rows` and the per-view
    FPNet logits `z_views` ({"single": z, "merged": z}); RDKit is imported only then."""
    cand = _candidates(evidence, pool, exclude, lib_hits)
    keys = pool.inchikey14[cand]
    rows, sims = _restrict_analogs(evidence, index, params)
    if len(cand) and len(rows):
        tanimoto = pool_mod.tanimoto(pool.fingerprints[cand], index.fingerprints[rows])
    else:
        tanimoto = np.zeros((len(cand), len(rows)))
    analog_sims = np.clip(np.asarray(sims, dtype=np.float64), 0.0, None)
    columns = None
    if with_evidence:
        from src import evidence as evidence_mod  # RDKit only on the evidence path
        from src import fragments

        if tanimoto.shape[1]:
            analog = (tanimoto * (analog_sims ** params.sim_power)[None, :]).max(axis=1)
        else:
            analog = np.zeros(len(cand))
        spectra = [] if query_rows is None else fragments.query_spectra(query_rows)
        columns = evidence_mod.evidence_columns(pool.smiles[cand], spectra,
                                                None if fp_packed is None else fp_packed[cand], z, z_views, analog)
    libagg = None
    if with_libagg:
        n_q = lib_detail.n_spectra if lib_detail is not None else 1
        per_spectrum = np.zeros((len(cand), n_q))
        same_adduct = np.zeros(len(cand))
        if lib_detail is not None:
            for i, key in enumerate(keys):
                scores = lib_detail.per_spectrum.get(key)
                if scores is not None:
                    per_spectrum[i] = scores
                    same_adduct[i] = lib_detail.same_adduct.get(key, 0.0)
        zero_shift = np.abs(index.neutral_mass[rows] - evidence.target_mass) <= ZERO_SHIFT_DA
        tan0 = tanimoto[:, zero_shift].max(axis=1) if zero_shift.any() and len(cand) else np.zeros(len(cand))
        libagg = {"per_spectrum": per_spectrum, "same_adduct": same_adduct, "tan_zero_shift": tan0}
    fp = fp_candidate_scores(cand, z, fp_packed)
    ev2 = None
    if with_ev2:
        from src import evidence2, fragments  # RDKit only on this path

        spectra = [] if query_rows is None else fragments.query_spectra(query_rows)
        analog_np = np.array([pool.row_of.get(key, -1) >= 0 and pool.source[pool.row_of[key]] == "coconut"
                              for key in index.inchikey14[rows]], dtype=bool)
        ev2 = evidence2.ev2_columns(pool.smiles[cand], spectra, None if fp_packed is None else fp_packed[cand], z, fp,
                                    tanimoto, analog_sims, analog_np,
                                    np.abs(pool.neutral_mass[cand] - evidence.target_mass), params.sim_power)
    return CandidateArrays(
        keys=keys,
        lib=np.array([lib_hits.get(key, 0.0) for key in keys], dtype=np.float64),
        tanimoto=tanimoto,
        analog_sims=analog_sims,
        fp=fp,
        mass_error=np.abs(pool.neutral_mass[cand] - evidence.target_mass),
        evidence=columns,
        libagg=libagg,
        ev2=ev2,
        isdb=None if isdb_sims_fn is None else np.asarray(isdb_sims_fn(keys), dtype=np.float64),
    )


def rank_evidence(
    evidence: MoleculeEvidence,
    pool: CandidatePool,
    index: AnalogIndex,
    lib_hits: dict,
    params: Channel2Params,
    exclude: frozenset = frozenset(),
    z=None,
    fp_packed=None,
    model=None,
    n_spectra: int = 1,
    mist_fn=None,
    z_views: dict | None = None,
    query_rows=None,
    lib_detail=None,
    simlib_fn=None,
    isdb_sims_fn=None,
    popularity: dict | None = None,
    diag: dict | None = None,
    scored: dict | None = None,
) -> list[str]:
    """`scored`: on the gate-free ranker path, filled with {"keys", "scores" (final, after the ISDB and popularity
    terms), "mass_error"} for the test-propagation second pass (`src.propagation.rerank`). `diag`: filled with {"top_raw": the highest raw ranker score} on the ranker path (FRIGID's selector,
    `src.frigid_stage`); nothing else changes. `simlib_fn(keys) -> term`: the ISDB library term (`src.simlib`; formula only, weighted by params.u).
    `isdb_sims_fn(keys) -> uncentred ISDB similarities` (NaN = uncovered): added to the gate-free ranker's
    standardized score with weight params.ranker_u (second-engine sheet 2026-10-06, ISDB step 1).
    Without `model`: the shipped formula (unchanged). With a trained ranker (sub-project C):
    gated candidates first by library score, the rest by the model, ties by mass error.
    `mist_fn(cand) -> scores | None`: the MIST view, averaged with FPNet (`fp_term_z`; formula only).
    `popularity`: {inchikey14: term} (`src.popularity.load`), added with weight params.ranker_pop (gate-free ranker)."""
    if model is None and params.ranker_pop:
        raise ValueError("params.ranker_pop is only wired into the gate-free ranker, not the formula")
    if model is not None and (mist_fn is not None or simlib_fn is not None):
        raise ValueError("the MIST view and the ISDB term are only wired into the formula, not the trained ranker")
    if model is not None:
        from src import ranker, ranker_features  # lightgbm only on the model path

        with_evidence = ranker.uses_evidence(model)
        with_libagg = ranker.uses_libagg(model)
        with_isdb = ranker.uses_isdb(model)
        with_ev2 = ranker.uses_ev2(model)
        if with_isdb and isdb_sims_fn is None:
            raise ValueError("the ranker has ISDB features: it needs the ISDB library")
        arrays = candidate_arrays(evidence, pool, index, lib_hits, params, exclude, z, fp_packed,
                                  z_views=z_views, query_rows=query_rows, with_evidence=with_evidence,
                                  lib_detail=lib_detail, with_libagg=with_libagg,
                                  isdb_sims_fn=isdb_sims_fn if with_isdb else None, with_ev2=with_ev2)
        if len(arrays.keys) == 0:
            return []
        feats = ranker_features.candidate_features(arrays, evidence.target_mass, n_spectra, params)
        scores = ranker.predict(model, feats)
        if diag is not None:
            diag["top_raw"] = float(np.max(scores))
        if params.ranker_u:
            if not with_libagg or isdb_sims_fn is None:
                raise ValueError("params.ranker_u needs a gate-free ranker and the ISDB library")
            from src import simlib  # numba only on this path

            sims = arrays.isdb if arrays.isdb is not None else isdb_sims_fn(arrays.keys)
            scores = standardize(scores) + params.ranker_u * simlib.zscore(sims)
        if params.ranker_pop:
            if not with_libagg or popularity is None:
                raise ValueError("params.ranker_pop needs a gate-free ranker and the popularity table")
            pop = np.array([popularity.get(key, 0.0) for key in arrays.keys], dtype=np.float64)
            scores = (scores if params.ranker_u else standardize(scores)) + params.ranker_pop * pop
        if scored is not None and with_libagg:
            scored.update(keys=arrays.keys, scores=np.asarray(scores, dtype=np.float64), mass_error=arrays.mass_error)
        if with_libagg:
            order = ranker.order_candidates_free(scores, arrays.mass_error)
        elif with_evidence:
            order = ranker.order_candidates_pinned(scores, arrays.lib, params.gate_tau, arrays.mass_error,
                                                   feats["formula_score"].to_numpy(np.float64))
        else:
            order = ranker.order_candidates(scores, arrays.lib, params.gate_tau, arrays.mass_error)
        return arrays.keys[order].tolist()
    cand = _candidates(evidence, pool, exclude, lib_hits)
    if len(cand) == 0:
        return []
    keys = pool.inchikey14[cand]
    rows, sims = _restrict_analogs(evidence, index, params)
    analog = analog_scores(pool.fingerprints[cand], index.fingerprints[rows], sims, params.sim_power)
    lib = np.array([lib_hits.get(key, 0.0) for key in keys])
    fp = fp_candidate_scores(cand, z, fp_packed)
    mist = None if mist_fn is None else mist_fn(cand)
    sim_term = simlib_fn(keys) if simlib_fn is not None and params.u else None
    score = combined_score(lib, analog, params, fp_term_z(fp, mist), sim_term)
    mass_error = np.abs(pool.neutral_mass[cand] - evidence.target_mass)
    return keys[np.lexsort((mass_error, -score))].tolist()


def mass_only_ranking(evidence: MoleculeEvidence, pool: CandidatePool, exclude: frozenset = frozenset()) -> list[str]:
    cand = _candidates(evidence, pool, exclude)
    mass_error = np.abs(pool.neutral_mass[cand] - evidence.target_mass)
    return pool.inchikey14[cand[np.argsort(mass_error, kind="stable")]].tolist()


def _simlib_fn(library, molecule_rows):
    queries = library.queries(molecule_rows)
    return lambda keys: library.term(keys, queries)


def _isdb_sims_fn(library, molecule_rows):
    queries = library.queries(molecule_rows)
    return lambda keys: library.max_similarities(keys, queries)


def predict_channel2(
    query_df: pd.DataFrame,
    pool: CandidatePool,
    index: AnalogIndex,
    lib_predictions: dict,
    params: Channel2Params,
    exclude: frozenset = frozenset(),
    fp_logits: dict | None = None,
    fp_packed=None,
    model=None,
    mist_scorer=None,
    fp_view_logits: dict | None = None,
    lib_details: dict | None = None,
    simlib=None,
    popularity: dict | None = None,
    diagnostics: dict | None = None,
    propagation=None,
    log=None,
) -> dict[str, list[str]]:
    """`propagation`: a `src.propagation.PropagationParams` -- after every molecule is ranked, a second pass reorders
    the gate-free ranker's lists with the test-to-test propagation term (sheet 2026-10-28); needs a gate-free ranker.
    `diagnostics`: if given, {molecule_id: {"top_raw": ...}} is filled for the ranker path (`rank_evidence`).
    `fp_view_logits`: {view: {molecule_id: z}} per FPNet view, for the evidence ranker. `lib_details`:
    {molecule_id: channel1.LibraryDetail} for the gate-free ranker. `simlib`: a `simlib.SimLibrary` / `MultiLibrary`, the
    ISDB term (used when params.u > 0, or by a gate-free ranker when params.ranker_u > 0)."""
    ranked = {}
    scored = {} if propagation is not None else None
    if propagation is not None:
        from src import ranker  # lightgbm only on the model path

        if model is None or not ranker.uses_libagg(model):
            raise ValueError("test propagation needs the gate-free ranker")
    ranker_isdb = False
    if model is not None and simlib is not None:
        from src import ranker  # lightgbm only on the model path

        ranker_isdb = bool(params.ranker_u) or ranker.uses_isdb(model)
    for molecule_id, molecule_rows in query_df.groupby("molecule_id", sort=False):
        evidence = gather_evidence(molecule_rows, pool, index, params)
        lib_hits = dict(lib_predictions.get(molecule_id, []))
        ranked[molecule_id] = rank_evidence(
            evidence, pool, index, lib_hits, params, exclude, z=(fp_logits or {}).get(molecule_id),
            fp_packed=fp_packed, model=model, n_spectra=len(molecule_rows),
            mist_fn=None if mist_scorer is None else (lambda cand, rows=molecule_rows: mist_scorer.scores(rows, cand)),
            z_views=None if fp_view_logits is None else {v: lg.get(molecule_id) for v, lg in fp_view_logits.items()},
            query_rows=molecule_rows,
            lib_detail=None if lib_details is None else lib_details.get(molecule_id),
            simlib_fn=None if simlib is None or not params.u else _simlib_fn(simlib, molecule_rows),
            isdb_sims_fn=_isdb_sims_fn(simlib, molecule_rows) if ranker_isdb else None,
            popularity=popularity,
            diag=None if diagnostics is None else diagnostics.setdefault(molecule_id, {}),
            scored=None if scored is None else scored.setdefault(molecule_id, {}),
        )
    if propagation is not None:
        from src import propagation as propagation_mod

        triples = {m: (s["keys"], s["scores"], s["mass_error"]) for m, s in scored.items() if s}
        reordered, stats = propagation_mod.rerank(query_df, triples, lambda keys: pool.fingerprints[
            [pool.row_of[k] for k in keys]], propagation)
        ranked.update(reordered)
        if log is not None:
            log(f"test propagation {propagation}: {stats}")
    return ranked
