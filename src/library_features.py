"""Library aggregate features of the gate-free ranker (spec 2026-10-01, 3.2). Pure numpy, no RDKit: called by
`ranker_features.candidate_features` on both the table builder's and the submission's path. The idea (per-spectrum
library consistency, FPNet/library agreement) comes from Özer's public engine; this is our own implementation."""
import numpy as np

from src.ranker_features import ISDB_FEATURES, LIBAGG_FEATURES


def _rank(x: np.ndarray) -> np.ndarray:
    """1 = largest; ties share the best rank."""
    order = np.argsort(-x, kind="stable")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(1, len(x) + 1)
    for value in np.unique(x):
        same = x == value
        ranks[same] = ranks[same].min()
    return ranks


def libagg_columns(lib, per_spectrum, same_adduct, fp_raw, analog, tan_zero_shift) -> dict:
    lib = np.asarray(lib, np.float64)
    ps = np.asarray(per_spectrum, np.float64)
    n = len(lib)
    padded = np.pad(ps, ((0, 0), (0, max(0, 3 - ps.shape[1]))))
    out = {
        "lib_mean": ps.mean(axis=1),
        "lib_top3": np.sort(padded, axis=1)[:, -3:].mean(axis=1),
        "lib_nspec": np.log1p((ps > 0).mean(axis=1)),
        "lib_same_adduct": np.asarray(same_adduct, np.float64),
        "lib_rank": np.where(lib > 0, 1.0 - (_rank(lib) - 1.0) / n, 0.0),
        "lib_gap": lib - lib.max(),
    }
    analog = np.asarray(analog, np.float64)
    if fp_raw is None:
        zeros = np.zeros(n)
        out.update(lib_x_fz=zeros, agree_lib=zeros, agree_analog=zeros)
    else:
        mr = (_rank(np.asarray(fp_raw, np.float64)) - 1.0) / max(n - 1, 1)  # 0 = FPNet's best
        agree_lib = 1.0 - mr[int(np.argmax(lib))] if lib.max() > 0 else 0.0
        agree_analog = 1.0 - mr[int(np.argmax(analog))] if analog.max() > 0 else 0.0
        out.update(lib_x_fz=lib * (1.0 - mr), agree_lib=np.full(n, agree_lib), agree_analog=np.full(n, agree_analog))
    out["tan_zero_shift"] = np.asarray(tan_zero_shift, np.float64)
    return {name: out[name] for name in LIBAGG_FEATURES}


def isdb_columns(sims) -> dict:
    """ISDB block from one molecule's uncentred similarities (NaN = no simulated spectrum to compare with,
    `simlib.max_similarities`). Uncovered candidates get 0 everywhere; rank 1 = the best covered one, down to 1 / n."""
    from src import simlib  # numba only when the block is asked for

    sims = np.asarray(sims, np.float64)
    covered = ~np.isnan(sims)
    n_covered = int(covered.sum())
    score = np.where(covered, sims, 0.0)
    rank, gap = np.zeros(len(sims)), np.zeros(len(sims))
    if n_covered:
        rank[covered] = 1.0 - (_rank(sims[covered]) - 1.0) / n_covered
        gap[covered] = sims[covered] - sims[covered].max()
    out = {"isdb_score": score, "isdb_covered": covered.astype(np.float64), "isdb_z": simlib.zscore(sims),
           "isdb_rank": rank, "isdb_gap": gap,
           "isdb_cov_share": np.full(len(sims), n_covered / len(sims) if len(sims) else 0.0)}
    return {name: out[name] for name in ISDB_FEATURES}
