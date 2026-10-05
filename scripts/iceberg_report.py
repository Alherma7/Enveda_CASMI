"""ICEBERG-simulated spectra as the simulated-library term of the formula, against ISDB, on report A and report B
(experiment sheet docs/research/2026-10-05-iceberg-experiment-sheet.md, step 1; rule pre-registered there).

Reference = the local form of kernel v23: old R1+R2 (v = 4) + ISDB positive and negative LOTUS at u = 8. Three more
settings on the same draws, same weight u = 8, nothing tuned:
  no_sim    the formula without any simulated-library term
  iceberg   ICEBERG [M+H]+ / [M-H]- libraries instead of ISDB
  both      ISDB and ICEBERG together (a candidate's similarity is the max over the libraries that cover it)

Per molecule, draw and condition it saves the RR of each setting plus what the notebook needs to judge whether the
term is new information: coverage, the truth's rank by the ICEBERG term alone, and, when the reference puts a wrong
candidate first, whether each signal on its own prefers the truth over that winner.

    python scripts/iceberg_report.py [--cohort A|B] [--limit N]

Writes data/processed/iceberg/report_rows_<cohort>.parquet (not with --limit).
"""
import argparse
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import channel2, class2eval, config, data, fpnet, simlib  # noqa: E402
from src import pool as pool_mod  # noqa: E402
from compare_fpnet_report_a import SPEC_COLS, V, averaged_logits  # noqa: E402
from isdb_library_report_a import CACHE, NEG_CACHE, SHIPPED, cohort_setup, load_runs  # noqa: E402

OUT = config.DATA_PROCESSED_DIR / "iceberg"
ICEBERG = (OUT / "iceberg_library_pos.parquet", OUT / "iceberg_library_neg.parquet")
U = 8.0  # the shipped weight of the simulated-library term; fixed (pre-registered)
SETTINGS = ("reference", "no_sim", "iceberg", "both")


def analog_term(mol, params) -> np.ndarray:
    inside = np.flatnonzero(mol.analog_distance <= params.analog_window_da)[: params.n_analog]
    if not len(inside):
        return np.zeros(len(mol.lib))
    return (mol.tanimoto[:, inside] * (mol.analog_sims[inside] ** params.sim_power)[None, :]).max(axis=1)


def order_of(mol, params, analog, fp_z, term, u) -> np.ndarray:
    score = channel2.combined_score(mol.lib, analog, dataclasses.replace(params, u=u), fp_z, term)
    return np.lexsort((mol.mass_error, -score))


def rr_of(order, truth_position) -> float:
    rank = int(np.flatnonzero(order == truth_position)[0]) + 1
    return 1.0 / rank if rank <= config.TOPN else 0.0


def raw_similarity(library, keys, queries) -> np.ndarray:
    """Uncentred max similarity per candidate over the libraries that cover it (NaN when uncovered / no query)."""
    parts = np.vstack([lib.similarities(keys, q)[0] for lib, q in zip(library.libraries, queries)])
    usable = ~np.isnan(parts).all(axis=0)
    sims = np.full(parts.shape[1], np.nan)
    sims[usable] = np.nanmax(parts[:, usable], axis=0)
    return sims


def molecule_row(mol, keys, params, libraries, queries) -> dict:
    t = mol.truth_position
    analog, fp_z = analog_term(mol, params), channel2.fp_term_z(mol.fp, mol.mist)
    terms, covered = {}, {}
    for name in ("isdb", "iceberg", "both"):
        terms[name], covered[name] = libraries[name].term_and_coverage(keys, queries[name])
    orders = {"reference": order_of(mol, params, analog, fp_z, terms["isdb"], U),
              "no_sim": order_of(mol, params, analog, fp_z, terms["isdb"], 0.0),
              "iceberg": order_of(mol, params, analog, fp_z, terms["iceberg"], U),
              "both": order_of(mol, params, analog, fp_z, terms["both"], U)}
    row = {f"rr_{s}": rr_of(orders[s], t) for s in SETTINGS}
    sims = raw_similarity(libraries["iceberg"], keys, queries["iceberg"])
    row.update(n_candidates=len(keys), lib_max=float(mol.lib.max()),
               cand_covered_isdb=float(covered["isdb"].mean()), cand_covered_iceberg=float(covered["iceberg"].mean()),
               truth_covered_isdb=bool(covered["isdb"][t]), truth_covered_iceberg=bool(covered["iceberg"][t]),
               has_iceberg_query=bool(any(queries["iceberg"])),
               # the truth's rank by ICEBERG similarity alone (uncovered candidates last; NaN when the truth has none)
               iceberg_only_rank=float(1 + np.sum(np.nan_to_num(sims, nan=-1.0) > sims[t])) if not np.isnan(sims[t]) else np.nan)
    winner = int(orders["reference"][0])
    gated = bool(mol.lib[winner] >= params.gate_tau)
    row.update(reference_wrong=winner != t, reference_winner_gated=gated)
    if winner != t and not gated:
        row.update(fpnet_prefers_truth=bool(fp_z[t] > fp_z[winner]) if fp_z is not None else None,
                   analog_prefers_truth=bool(analog[t] > analog[winner]),
                   isdb_prefers_truth=bool(terms["isdb"][t] > terms["isdb"][winner]),
                   iceberg_prefers_truth=bool(terms["iceberg"][t] > terms["iceberg"][winner]),
                   iceberg_has_both=bool(covered["iceberg"][t] and covered["iceberg"][winner]))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="molecules per draw (smoke test only)")
    parser.add_argument("--cohort", choices=("A", "B"), default="A")
    args = parser.parse_args()

    isdb_paths = (CACHE, NEG_CACHE)
    libraries = {"isdb": simlib.load(isdb_paths), "iceberg": simlib.load(ICEBERG), "both": simlib.load(isdb_paths + ICEBERG)}
    print({name: len(lib) for name, lib in libraries.items()}, flush=True)
    pool = pool_mod.load_pool()
    fp_packed = pool_mod.load_fpnet_fingerprints(name="fp_fpnet.npy")
    models = [(fpnet.load_checkpoint(ROOT / ck, "cpu")[0], view) for ck, view in SHIPPED]
    held, libs, tags, excl = cohort_setup(args.cohort, pool)
    runs, index = load_runs(tags, args.limit)
    meta = data.load_metadata(config.TRAIN_PARQUET)
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
    query_pool = meta.index[meta["inchikey14"].isin(set(held)) & meta["ingest_lib"].isin(libs)]
    params = dataclasses.replace(channel2.SHIPPED_PARAMS, v=V)

    rows, t0 = [], time.time()
    for d in range(len(runs[tags[0]])):
        q = data.load_rows_by_position(config.TRAIN_PARQUET, class2eval.sample_query_rows(meta, query_pool, counts, seed=d),
                                       columns=SPEC_COLS)
        q["molecule_id"] = q["inchikey14"]
        n_spec = q.groupby("molecule_id").size().to_dict()
        for tag in tags:
            matches = all(n_spec[m] == runs[tag][d]["n_spectra"][m] for m in runs[tag][d]["evidence"])
            assert matches, f"draw {d} {tag} does not match notebook 05"
        z = averaged_logits(models, q)
        groups = dict(tuple(q.groupby("molecule_id")))
        empty = q.iloc[:0]
        for tag in tags:
            run = runs[tag][d]
            prep = class2eval.prepare_molecules(run["evidence"], run["lib"], pool, index[tag], excl[tag], z, fp_packed)
            for (truth, ev), mol in zip(run["evidence"].items(), prep):
                base = {"molecule": truth, "draw": d, "cond": tag}
                if mol is None:  # the truth is not among the candidates: RR 0 in every setting
                    rows.append({**base, **{f"rr_{s}": 0.0 for s in SETTINGS}, "truth_in_candidates": False})
                    continue
                keys = pool.inchikey14[channel2._candidates(ev, pool, excl[tag], dict(run["lib"].get(truth, [])))]
                sub = groups.get(truth, empty)
                queries = {name: lib.queries(sub) for name, lib in libraries.items()}
                rows.append({**base, "truth_in_candidates": True, **molecule_row(mol, keys, params, libraries, queries)})
        print(f"[{time.time() - t0:5.0f}s] draw {d} done", flush=True)

    table = pd.DataFrame(rows)
    per = table.groupby(["cond", "molecule"])[[f"rr_{s}" for s in SETTINGS]].mean()
    print(per.groupby("cond").mean().round(4).to_string())
    if not args.limit:
        OUT.mkdir(parents=True, exist_ok=True)
        table.to_parquet(OUT / f"report_rows_{args.cohort}.parquet", index=False)
        print(f"wrote {OUT / f'report_rows_{args.cohort}.parquet'}")


if __name__ == "__main__":
    main()
