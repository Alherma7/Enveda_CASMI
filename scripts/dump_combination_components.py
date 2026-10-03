"""Per-candidate components of the reference formula on notebook 05's draws (experiment sheet
docs/research/2026-10-02-combination-experiment-sheet.md, step 2: diagnosis).

For every molecule and draw whose truth is among the candidates, saves the arrays the formula combines
(lib, analog at the shipped parameters, raw FPNet f.z, ISDB pos+neg term, mass error) and the truth's position,
so combination rules can be compared offline without rerunning models. Reference = kernel v23: R1+R2 (v = 4)
+ ISDB positive and negative LOTUS (u = 8).

    python scripts/dump_combination_components.py [--cohort A|B] [--limit N]

Writes data/processed/bench/combination_components_<cohort>.pkl (a list of dicts).
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import channel2, class2eval, config, data, fpnet  # noqa: E402
from src import pool as pool_mod  # noqa: E402
import isdb_library_report_a as isdb_a  # noqa: E402
from compare_fpnet_report_a import SPEC_COLS, averaged_logits  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="molecules per draw (smoke test only)")
    parser.add_argument("--cohort", choices=("A", "B"), default="A")
    args = parser.parse_args()

    library = isdb_a.build_arm_library("neg")  # positive + negative LOTUS, the reference
    pool = pool_mod.load_pool()
    fp_packed = pool_mod.load_fpnet_fingerprints(name="fp_fpnet.npy")
    models = [(fpnet.load_checkpoint(ROOT / ck, "cpu")[0], view) for ck, view in isdb_a.SHIPPED]
    held, libs, tags, excl = isdb_a.cohort_setup(args.cohort, pool)
    runs, index = isdb_a.load_runs(tags, args.limit)
    meta = data.load_metadata(config.TRAIN_PARQUET)
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
    query_pool = meta.index[meta["inchikey14"].isin(set(held)) & meta["ingest_lib"].isin(libs)]
    params = channel2.SHIPPED_PARAMS

    out, t0 = [], time.time()
    for d in range(len(runs[tags[0]])):
        q = data.load_rows_by_position(config.TRAIN_PARQUET, class2eval.sample_query_rows(meta, query_pool, counts, seed=d),
                                       columns=SPEC_COLS)
        q["molecule_id"] = q["inchikey14"]
        z = averaged_logits(models, q)
        queries = {key: library.queries(sub) for key, sub in q.groupby("molecule_id")}
        empty = library.queries(q.iloc[:0])
        for tag in tags:
            run = runs[tag][d]
            prep = class2eval.prepare_molecules(run["evidence"], run["lib"], pool, index[tag], excl[tag], z, fp_packed)
            for (truth, ev), mol in zip(run["evidence"].items(), prep):
                row = {"molecule": truth, "draw": d, "cond": tag, "n_spectra": run["n_spectra"][truth]}
                if mol is not None:
                    cand = channel2._candidates(ev, pool, excl[tag], dict(run["lib"].get(truth, [])))
                    term, covered = library.term_and_coverage(pool.inchikey14[cand], queries.get(truth, empty))
                    inside = np.flatnonzero(mol.analog_distance <= params.analog_window_da)[: params.n_analog]
                    if len(inside):
                        weights = mol.analog_sims[inside] ** params.sim_power
                        analog = (mol.tanimoto[:, inside] * weights[None, :]).max(axis=1)
                    else:
                        analog = np.zeros(len(mol.lib))
                    row.update(truth_position=mol.truth_position, lib=mol.lib.astype(np.float32),
                               analog=analog.astype(np.float32), fp=None if mol.fp is None else mol.fp.astype(np.float32),
                               isdb=np.asarray(term, dtype=np.float32), isdb_covered=np.asarray(covered, dtype=bool),
                               mass_error=mol.mass_error.astype(np.float32),
                               top_analog_sim=float(mol.analog_sims[inside].max()) if len(inside) else 0.0)
                out.append(row)
        print(f"[{time.time() - t0:5.0f}s] draw {d} done", flush=True)

    dest = config.DATA_PROCESSED_DIR / "bench" / (f"combination_components_{args.cohort}" + ("_smoke" if args.limit else "") + ".pkl")
    with open(dest, "wb") as fh:
        pickle.dump(out, fh)
    print(f"wrote {dest} ({len(out):,} molecule-draws)")


if __name__ == "__main__":
    main()
