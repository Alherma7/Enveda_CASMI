"""Test-to-test propagation (sheet docs/research/2026-10-28-test-propagation-sheet.md): the train-analog idea applied
among the molecules of one test set. Molecule i's candidates gain u * T_i(c), with
`T_i(c) = max_j s_ij * sum_k pi_jk * Tanimoto(c, c_jk)` over the other molecules j whose spectral similarity to i
(`analogs.molecule_analogs`, the train-analog function) reaches a fixed floor; pi_j = softmax of j's reference scores
over its top candidates. The spectra index is keyed by molecule and holds NO fingerprints: the term only ever reads
the fingerprints of j's candidates (or, in the oracle, ones the caller passes explicitly)."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import analogs, channel2, features, similarity
from src import pool as pool_mod
from src.analogs import AnalogIndex

SIM_FLOOR = 0.5
WINDOW_DA = 200.0
TOLERANCE = 0.01
TOP_K = 5


@dataclass(frozen=True)
class PropagationParams:
    """The submission's switch (sheet, step 2). form "M": best neighbour, confidence-weighted over the anchor's top
    `top_k` (5); form "N": NAP Consensus, sum over neighbours of sig(sim * max Tanimoto to the anchor's top `top_k` (10))."""

    form: str = "M"
    u: float = 4.0
    tau: float = 1.0
    floor: float = SIM_FLOOR
    top_k: int | None = None
    """None = the form's own: 5 for M, 10 for N (NAP's n-first default)."""

    def __post_init__(self):
        if self.form not in ("M", "N"):
            raise ValueError(f"unknown propagation form {self.form!r}")
        if self.top_k is None:
            object.__setattr__(self, "top_k", TOP_K if self.form == "M" else 10)


@dataclass
class Neighbour:
    molecule: str
    sim: float


def representative_row(rows: pd.DataFrame):
    """Label of the valid-mass row with the most raw peaks (the analog index's "richest spectrum"); None if none."""
    mass = features.neutral_mass(rows["precursor_mz"].to_numpy(), rows["adduct"].to_numpy())
    valid = ~np.isnan(mass)
    if not valid.any():
        return None
    n_peaks = np.array([len(m) for m in rows["ms2_mzs"].to_numpy()])
    n_peaks[~valid] = -1
    return rows.index[int(np.argmax(n_peaks))]


def build_index(members: dict) -> AnalogIndex:
    """{molecule: its query rows} -> one cleaned representative per molecule (cleaned as `analogs._clean_rows`), in
    neutral-mass order. `inchikey14` holds the molecule ids; `fingerprints` is empty on purpose."""
    keys, mass, mzs, probs = [], [], [], []
    for molecule, rows in members.items():
        label = representative_row(rows)
        if label is None:
            continue
        row = rows.loc[label]
        mz, p = similarity.clean_spectrum(row["ms2_mzs"], row["ms2_normalized_intensities"],
                                          precursor_mz=row["precursor_mz"], intensity_floor=0.002, max_peaks=256,
                                          intensity_power=1.0, entropy_weight=True)
        keys.append(molecule)
        mass.append(float(features.neutral_mass(np.array([row["precursor_mz"]]), np.array([row["adduct"]]))[0]))
        mzs.append(mz)
        probs.append(p)
    order = np.argsort(np.asarray(mass, dtype=np.float64), kind="stable")
    return AnalogIndex(inchikey14=np.asarray(keys, dtype=object)[order], neutral_mass=np.asarray(mass)[order],
                       store=analogs.fastsim.pack_spectra([mzs[i] for i in order], [probs[i] for i in order]),
                       fingerprints=np.empty((0, pool_mod.FP_BYTES), dtype=np.uint8))


def neighbours(members: dict, floor: float = SIM_FLOOR, window_da: float = WINDOW_DA,
               tolerance: float = TOLERANCE) -> dict:
    """{molecule: [Neighbour, ...]} within one test set: every other molecule whose representative scores >= `floor`
    against the molecule's spectra (all its valid rows, cleaned as `channel2._clean_spectra`), best first."""
    index = build_index(members)
    out = {}
    for molecule, rows in members.items():
        mass = features.neutral_mass(rows["precursor_mz"].to_numpy(), rows["adduct"].to_numpy())
        valid = ~np.isnan(mass)
        if not valid.any() or len(index.inchikey14) == 0:
            out[molecule] = []
            continue
        idx, sims = analogs.molecule_analogs(index, channel2._clean_spectra(rows.loc[valid]), float(np.median(mass[valid])),
                                             window_da=window_da, n_analog=len(index.inchikey14), tolerance=tolerance)
        out[molecule] = [Neighbour(str(index.inchikey14[k]), float(s)) for k, s in zip(idx, sims)
                         if s >= floor and index.inchikey14[k] != molecule]
    return out


def softmax_top(scores: np.ndarray, k: int = TOP_K, tau: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """(positions of the top `k` scores, their softmax probabilities at temperature `tau`, renormalised over the k)."""
    scores = np.asarray(scores, dtype=np.float64)
    top = np.argsort(-scores, kind="stable")[:k]
    z = (scores[top] - scores[top].max()) / tau
    p = np.exp(z)
    return top, p / p.sum()


def term(candidate_fps: np.ndarray, anchors: list) -> np.ndarray:
    """T(c) = max over anchors (sim, fps (k, FP_BYTES), probs (k,)) of sim * sum_k probs_k * Tanimoto(c, fps_k);
    zeros without anchors."""
    out = np.zeros(len(candidate_fps))
    for sim, fps, probs in anchors:
        if len(fps):
            out = np.maximum(out, sim * (pool_mod.tanimoto(candidate_fps, fps) @ np.asarray(probs, dtype=np.float64)))
    return out


def nap_sigmoid(x: np.ndarray) -> np.ndarray:
    """MetFusion's sigmoid as NAP uses it (beta = -9, gamma = 0.6; our reading of the paper: 1 / (1 + exp(-9 (x - 0.6))))."""
    return 1.0 / (1.0 + np.exp(-9.0 * (np.asarray(x, dtype=np.float64) - 0.6)))


def term_nap(candidate_fps: np.ndarray, anchors: list) -> np.ndarray:
    """Form N, NAP Consensus as published: T(c) = sum over anchors (sim, fps (k, FP_BYTES)) of
    sig(sim * max_k Tanimoto(c, fps_k)); every anchor candidate counts the same. Zeros without anchors."""
    out = np.zeros(len(candidate_fps))
    for sim, fps in anchors:
        if len(fps):
            out += nap_sigmoid(sim * pool_mod.tanimoto(candidate_fps, fps).max(axis=1))
    return out


def rerank(query_df: pd.DataFrame, scored: dict, fingerprints_of, params: PropagationParams) -> tuple[dict, dict]:
    """Second pass over a whole test set. `scored`: {molecule_id: (keys, final scores, mass errors)} from the ranker
    path (`channel2.rank_evidence(scored=...)`); `fingerprints_of(keys) -> (n, FP_BYTES)` (pool fingerprints).
    Returns ({molecule_id: reordered keys} for every scored molecule, stats). Each molecule's anchors are its
    neighbours' top `params.top_k` candidates (softmax at `params.tau` for form M, equal weight for form N); its order =
    scores + u * T, ties by mass error (the gate-free order)."""
    from src import ranker  # the ranker path is already loaded when this runs

    members = {m: rows for m, rows in query_df.groupby("molecule_id", sort=False) if m in scored}
    near = neighbours(members, floor=params.floor)
    top = {}
    for m, (keys, scores, _err) in scored.items():
        scores = np.asarray(scores, dtype=np.float64)
        if len(keys) and np.isfinite(scores).all():
            pos, probs = softmax_top(scores, params.top_k, params.tau)
            top[m] = (keys[pos], fingerprints_of(keys[pos]), probs)
    out, touched, changed_top1 = {}, 0, 0
    for m, (keys, scores, err) in scored.items():
        scores = np.asarray(scores, dtype=np.float64)
        anchors = [(n.sim, *top[n.molecule]) for n in near.get(m, []) if n.molecule in top]
        if not len(keys) or not anchors:
            out[m] = list(keys[ranker.order_candidates_free(scores, err)]) if len(keys) else []
            continue
        fps = fingerprints_of(keys)
        # a candidate that IS one of a neighbour's anchor structures gets no boost from it: two molecule_ids are two
        # structures, and the term is meant to lift relatives, not the neighbour's own answer (review 2026-10-28)
        t = np.zeros(len(keys))
        for sim, a_keys, a_fps, probs in anchors:
            same = np.asarray(keys)[:, None] == np.asarray(a_keys)[None, :]
            tan = np.where(same, 0.0, pool_mod.tanimoto(fps, a_fps))
            if params.form == "M":
                t = np.maximum(t, sim * (tan @ probs))
            else:
                t += nap_sigmoid(sim * tan.max(axis=1))
        before = ranker.order_candidates_free(scores, err)
        after = ranker.order_candidates_free(scores + params.u * t, err)
        touched += 1
        changed_top1 += int(before[0] != after[0])
        out[m] = list(keys[after])
    stats = {"molecules": len(scored), "with_neighbours": sum(bool(v) for v in near.values()),
             "reordered": touched, "top1_changed": changed_top1}
    return out, stats


def has_relative(neigh: list, truth_fp: dict, molecule: str, threshold: float = 0.7) -> bool | None:
    """P0a: does any neighbour's true structure have Tanimoto >= `threshold` with the molecule's? None when the
    molecule's own fingerprint is unknown."""
    own = truth_fp.get(molecule)
    if own is None:
        return None
    others = [truth_fp[n.molecule] for n in neigh if n.molecule in truth_fp]
    if not others:
        return False
    return bool((pool_mod.tanimoto(own[None, :], np.stack(others)) >= threshold).any())
