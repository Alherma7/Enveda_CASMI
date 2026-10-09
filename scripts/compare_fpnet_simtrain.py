"""FPNet trained with ICEBERG simulated spectra against its control, on report A and report B (sheet
docs/research/2026-10-05-fpnet-simulated-training-sheet.md, arm T; rule fixed there before training).

Both weight sets are scored on the same query draws inside the local reference formula of the sheet: v = 4 plus the
ISDB term (positive and negative LOTUS) at u = 8. Per molecule, draw and condition it saves the RR of each set and,
without deciding anything, FPNet's own rank of the truth among the candidates (is the network learning, or is the
formula not using it?). Molecules are split into seen / not seen by the simulator (MassSpecGym training structures).

    python scripts/compare_fpnet_simtrain.py [--cohort A|B] [--limit N]
        [--control models/fpnet/s_ctr_aug_seed1/best.pt:single,models/fpnet/m_ctr_aug_seed1/best.pt:merged]
        [--new models/fpnet/s_ctr_aug_seed1/best.pt:single,models/fpnet/m_ctr_aug_icesim_seed1/best.pt:merged]

Writes data/processed/iceberg/simtrain/{rows_<cohort>.parquet, summary_<cohort>.csv} (not with --limit).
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
from src import channel2, class2eval, config, data, evaluate, fpnet, simlib  # noqa: E402
from src import pool as pool_mod  # noqa: E402
from compare_fpnet_report_a import SPEC_COLS, V, averaged_logits  # noqa: E402
from iceberg_report import U, analog_term, order_of, rr_of  # noqa: E402
from isdb_library_report_a import CACHE, NEG_CACHE, cohort_setup, load_runs  # noqa: E402

OUT = config.DATA_PROCESSED_DIR / "iceberg" / "simtrain"
CONTROL = "models/fpnet/s_ctr_aug_seed1/best.pt:single,models/fpnet/m_ctr_aug_seed1/best.pt:merged"
NEW = "models/fpnet/s_ctr_aug_seed1/best.pt:single,models/fpnet/m_ctr_aug_icesim_seed1/best.pt:merged"
SETS = ("control", "new")


def load_set(text: str, fp_packed) -> list:
    models = []
    for spec in text.split(","):
        checkpoint, view = spec.rsplit(":", 1)
        model, _bits = fpnet.load_checkpoint(ROOT / checkpoint, "cpu")
        fpnet.check_compatible(model, fp_packed)
        models.append((model, view))
    return models


def summarize(table: pd.DataFrame, seen: set) -> pd.DataFrame:
    """new - control per molecule (mean of its draws), by condition and seen / not seen, with a paired bootstrap CI."""
    per = table.groupby(["cond", "molecule"])[[f"rr_{s}" for s in SETS] + [f"fp_top1_{s}" for s in SETS]].mean()
    rows = []
    for cond, part in per.groupby(level="cond"):
        part = part.droplevel("cond")
        is_seen = part.index.isin(seen)
        for label, mask in (("all", np.ones(len(part), bool)), ("seen by the simulator", is_seen), ("not seen", ~is_seen)):
            if not mask.any():
                continue
            sub = part[mask]
            delta = (sub["rr_new"] - sub["rr_control"]).to_numpy()
            low, high = evaluate.paired_bootstrap_ci(delta, random_state=config.RANDOM_STATE)
            rows.append({"cond": cond, "molecules": label, "n": int(mask.sum()), "control": sub["rr_control"].mean(),
                         "new": sub["rr_new"].mean(), "delta": delta.mean(), "ci_low": low, "ci_high": high,
                         "fpnet_alone_top1_control": sub["fp_top1_control"].mean(), "fpnet_alone_top1_new": sub["fp_top1_new"].mean()})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=("A", "B"), default="B")
    parser.add_argument("--control", default=CONTROL)
    parser.add_argument("--new", default=NEW)
    parser.add_argument("--limit", type=int, default=None, help="molecules per draw (smoke test only)")
    args = parser.parse_args()

    library = simlib.load((CACHE, NEG_CACHE))
    pool = pool_mod.load_pool()
    fp_packed = pool_mod.load_fpnet_fingerprints(name="fp_fpnet.npy")
    models = {"control": load_set(args.control, fp_packed), "new": load_set(args.new, fp_packed)}
    held, libs, tags, excl = cohort_setup(args.cohort, pool)
    runs, index = load_runs(tags, args.limit)
    meta = data.load_metadata(config.TRAIN_PARQUET)
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
    query_pool = meta.index[meta["inchikey14"].isin(set(held)) & meta["ingest_lib"].isin(libs)]
    params = dataclasses.replace(channel2.SHIPPED_PARAMS, v=V)

    rows, t0 = {}, time.time()
    for d in range(len(runs[tags[0]])):
        q = data.load_rows_by_position(config.TRAIN_PARQUET, class2eval.sample_query_rows(meta, query_pool, counts, seed=d),
                                       columns=SPEC_COLS)
        q["molecule_id"] = q["inchikey14"]
        n_spec = q.groupby("molecule_id").size().to_dict()
        groups, empty = dict(tuple(q.groupby("molecule_id"))), q.iloc[:0]
        for name in SETS:
            z = averaged_logits(models[name], q)
            for tag in tags:
                run = runs[tag][d]
                assert all(n_spec[m] == run["n_spectra"][m] for m in run["evidence"]), f"draw {d} {tag} does not match notebook 05"
                prep = class2eval.prepare_molecules(run["evidence"], run["lib"], pool, index[tag], excl[tag], z, fp_packed)
                for (truth, ev), mol in zip(run["evidence"].items(), prep):
                    row = rows.setdefault((truth, d, tag), {"molecule": truth, "draw": d, "cond": tag})
                    if mol is None:  # the truth is not among the candidates: RR 0 whatever the weights
                        row.update({f"rr_{name}": 0.0, f"fp_top1_{name}": 0.0, "truth_in_candidates": False})
                        continue
                    keys = pool.inchikey14[channel2._candidates(ev, pool, excl[tag], dict(run["lib"].get(truth, [])))]
                    term, _covered = library.term_and_coverage(keys, library.queries(groups.get(truth, empty)))
                    fp_z = channel2.fp_term_z(mol.fp, mol.mist)
                    order = order_of(mol, params, analog_term(mol, params), fp_z, term, U)
                    fp_rank = 1 + int((fp_z > fp_z[mol.truth_position]).sum()) if fp_z is not None else np.nan
                    row.update({f"rr_{name}": rr_of(order, mol.truth_position), f"fp_top1_{name}": float(fp_rank == 1),
                                f"fp_rank_{name}": fp_rank, "truth_in_candidates": True, "n_candidates": len(keys)})
        print(f"[{time.time() - t0:5.0f}s] draw {d} done", flush=True)

    table = pd.DataFrame(list(rows.values()))
    folds = pd.read_csv(config.DATA_PROCESSED_DIR / "iceberg" / "massspecgym_folds.csv", index_col=0)["fold"]
    seen = set(folds.index[folds == "train"])
    print(f"simulator folds of the cohort's molecules: {folds.reindex(sorted(set(table['molecule']))).fillna('not in MassSpecGym').value_counts().to_dict()}")
    summary = summarize(table, seen)
    print(summary.round(4).to_string(index=False))
    if not args.limit:
        OUT.mkdir(parents=True, exist_ok=True)
        table.assign(seen=table["molecule"].isin(seen)).to_parquet(OUT / f"rows_{args.cohort}.parquet", index=False)
        summary.to_csv(OUT / f"summary_{args.cohort}.csv", index=False)
        print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
