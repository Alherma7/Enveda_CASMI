"""Paired report-A comparison of two FPNet weight sets inside the shipped formula (plan 2026-09-30-fpnet-isdb,
Task 5; also the seed-noise check R1+R2 seed 1 vs the shipped R1+R2). Reuses notebook 05's report-A evidence
(`runs_A2.pkl` Class-2 condition, `runs_A1.pkl` Class-1 condition), recomputes the FPNet logits of both sets on
the same query draws, and prints per condition and mixed (0.83 x A2 + 0.17 x A1) per-molecule deltas B - A at
v = 4 with a paired bootstrap CI. Results go to data/processed/bench/compare_<A>_vs_<B>.csv.

    python scripts/compare_fpnet_report_a.py A=CKPT:VIEW[,CKPT:VIEW] B=CKPT:VIEW[,CKPT:VIEW] [--limit N]

Several CKPT:VIEW of one set are averaged (logits), as `submission.build_channel2_submission` does.
"""
import argparse
import dataclasses
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import channel2, class2eval, config, data, evaluate, fpnet, fpnet_data  # noqa: E402
from src import pool as pool_mod  # noqa: E402

P_CLASS1 = 0.17
V = 4.0
DIAG = config.DATA_PROCESSED_DIR / "diagnosis"
SPEC_COLS = ["inchikey14", "precursor_mz", "adduct", "instrument_type", "ionization_mode", "collision_energy_ev",
             "ms2_mzs", "ms2_normalized_intensities"]


def parse_set(text: str) -> tuple[str, list[tuple[str, str]]]:
    name, specs = text.split("=", 1)
    return name, [tuple(s.rsplit(":", 1)) for s in specs.split(",")]


def averaged_logits(models, q) -> dict:
    per_view = [fpnet.molecule_logits(m, q, view) for m, view in models]
    keys = set().union(*per_view)
    z = {}
    for key in keys:
        found = [out[key] for out in per_view if out.get(key) is not None]
        z[key] = np.mean(found, axis=0) if found else None
    return z


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sets", nargs=2)
    parser.add_argument("--limit", type=int, default=None, help="molecules per draw (smoke test only)")
    args = parser.parse_args()
    sets = [parse_set(s) for s in args.sets]

    pool = pool_mod.load_pool()
    fp_packed = pool_mod.load_fpnet_fingerprints(name="fp_fpnet.npy")
    models = {}
    for name, specs in sets:
        models[name] = []
        for checkpoint, view in specs:
            model, _bits = fpnet.load_checkpoint(ROOT / checkpoint, "cpu")
            fpnet.check_compatible(model, fp_packed)
            models[name].append((model, view))
    ra = fpnet_data.load_cohorts()["report_a"]
    excl = {"A2": class2eval.pool_exclusions(set(ra), pool), "A1": frozenset()}  # as notebook 05
    runs, index = {}, {}
    for tag in ("A2", "A1"):
        with open(DIAG / f"runs_{tag}.pkl", "rb") as fh:
            runs[tag], index[tag] = pickle.load(fh)
        if args.limit:
            for run in runs[tag]:
                run["evidence"] = dict(list(run["evidence"].items())[:args.limit])
    meta = data.load_metadata(config.TRAIN_PARQUET)
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
    query_pool = meta.index[meta["inchikey14"].isin(set(ra)) & meta["ingest_lib"].isin((class2eval.REPORT_LIB,))]
    params = dataclasses.replace(channel2.SHIPPED_PARAMS, v=V)

    rows, t0 = [], time.time()
    for d in range(len(runs["A2"])):
        q = data.load_rows_by_position(config.TRAIN_PARQUET, class2eval.sample_query_rows(meta, query_pool, counts, seed=d),
                                       columns=SPEC_COLS)
        q["molecule_id"] = q["inchikey14"]
        n_spec = q.groupby("molecule_id").size().to_dict()
        for tag in ("A2", "A1"):
            assert all(n_spec[m] == runs[tag][d]["n_spectra"][m] for m in runs[tag][d]["evidence"]), \
                f"draw {d} {tag} does not match notebook 05"
        for name, _ in sets:
            z = averaged_logits(models[name], q)
            for tag in ("A2", "A1"):
                run = runs[tag][d]
                prep = class2eval.prepare_molecules(run["evidence"], run["lib"], pool, index[tag], excl[tag], z, fp_packed)
                rr = class2eval.channel2_rr(prep, params)
                rows += [{"molecule": m, "draw": d, "cond": tag, "model": name, "rr": r} for m, r in zip(run["evidence"], rr)]
        print(f"[{time.time() - t0:5.0f}s] draw {d} done", flush=True)

    table = pd.DataFrame(rows)
    per_mol = table.groupby(["cond", "model", "molecule"])["rr"].mean().unstack("model")
    (a, _), (b, _) = sets
    delta = (per_mol[b] - per_mol[a]).unstack("cond")
    out = []
    for label, series in [("A2 (class 2)", delta["A2"]), ("A1 (class 1)", delta["A1"]),
                          ("mixed 0.83/0.17", (1 - P_CLASS1) * delta["A2"] + P_CLASS1 * delta["A1"])]:
        series = series.dropna()
        low, high = evaluate.paired_bootstrap_ci(series.to_numpy(), random_state=config.RANDOM_STATE)
        out.append({"condition": label, "n": len(series), "delta": series.mean(), "ci_low": low, "ci_high": high})
    for tag in ("A2", "A1"):
        print(f"{tag} mean RR@25 at v={V}: " + " | ".join(f"{n} {per_mol.loc[tag, n].mean():.4f}" for n, _ in sets))
    result = pd.DataFrame(out)
    print(f"{b} - {a}:")
    print(result.round(4).to_string(index=False))
    if not args.limit:
        dest = config.DATA_PROCESSED_DIR / "bench"
        dest.mkdir(parents=True, exist_ok=True)
        table.to_parquet(dest / f"compare_{a}_vs_{b}_rows.parquet", index=False)
        result.to_csv(dest / f"compare_{a}_vs_{b}.csv", index=False)


if __name__ == "__main__":
    main()
