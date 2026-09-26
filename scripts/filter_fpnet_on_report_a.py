"""Local filter for a retrained FPNet (validation policy, README): on report A (np-examples,
never trained on), compare its Channel-2 RR@25 and its f.z-alone MRR with our `all` and the
public s2 weights, reusing the report-A evidence saved by notebook 05 (`runs_A2.pkl`).

    python scripts/filter_fpnet_on_report_a.py NAME FP_FILE CHECKPOINT:VIEW [CHECKPOINT:VIEW ...]

Several CHECKPOINT:VIEW pairs are averaged (logits), as `submission.build_channel2_submission` does.
"""
import dataclasses
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import channel2, class2eval, config, data, evaluate, fpnet, fpnet_data, fpnet_train  # noqa: E402
from src import pool as pool_mod  # noqa: E402

SPEC_COLS = ["inchikey14", "precursor_mz", "adduct", "instrument_type", "ionization_mode", "collision_energy_ev",
             "ms2_mzs", "ms2_normalized_intensities"]


def main(name, fp_file, *views):
    cohorts = fpnet_data.load_cohorts()
    ra = set(cohorts["report_a"])
    pool = pool_mod.load_pool()
    fp_packed = pool_mod.load_fpnet_fingerprints(name=fp_file)
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    models = []
    for spec in views:
        checkpoint, view = spec.rsplit(":", 1)
        model, _bits = fpnet.load_checkpoint(checkpoint, device)
        fpnet.check_compatible(model, fp_packed)
        models.append((model, view))
    fpnet_data.assert_no_leak(set(cohorts["train"]) | set(cohorts["internal_val"]),
                              {k: cohorts[k] for k in fpnet_data.EVALUATION_COHORTS})
    with open(ROOT / "data/processed/diagnosis/runs_A2.pkl", "rb") as fh:
        runs, index = pickle.load(fh)
    meta = data.load_metadata(config.TRAIN_PARQUET)
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
    query_pool = meta.index[meta["inchikey14"].isin(ra) & meta["ingest_lib"].isin((class2eval.REPORT_LIB,))]
    excl = class2eval.pool_exclusions(ra, pool)
    table = pd.read_parquet(ROOT / "data/processed/diagnosis/A2.parquet")
    rows, alone = [], []
    for d, run in enumerate(runs):
        q = data.load_rows_by_position(config.TRAIN_PARQUET, class2eval.sample_query_rows(meta, query_pool, counts, seed=d),
                                       columns=SPEC_COLS)
        q["molecule_id"] = q["inchikey14"]
        assert q.groupby("molecule_id").size().to_dict() == run["n_spectra"], "draw does not match notebook 05"
        per_view = [fpnet.molecule_logits(m, q, view) for m, view in models]
        z = {}
        for key in per_view[0]:
            found = [out[key] for out in per_view if out.get(key) is not None]
            z[key] = np.mean(found, axis=0) if found else None
        alone.append(fpnet_train.window_mrr(z, pool, fp_packed)["window_mrr"])
        prep = class2eval.prepare_molecules(run["evidence"], run["lib"], pool, index, excl, z, fp_packed)
        for v in (0.0, 1.0, 2.0, 4.0, 8.0):
            rr = class2eval.channel2_rr(prep, dataclasses.replace(channel2.SHIPPED_PARAMS, v=v))
            rows += [{"molecule": m, "draw": d, "model": name, "v": v, "rr": r} for m, r in zip(run["evidence"], rr)]
    new = pd.DataFrame(rows)
    both = pd.concat([table[(table.variant == "base") & table.model.isin(["all", "public_s2"])], new])
    print(both.groupby(["model", "v"])["rr"].mean().unstack("v").round(4).to_string())
    print(f"{name} f.z-alone window MRR on report A: {np.mean(alone):.4f}")
    for other in ("all", "public_s2"):
        for v in (1.0, 4.0):
            x = both[(both.model == name) & (both.v == v)].groupby("molecule")["rr"].mean()
            y = both[(both.model == other) & (both.v == v)].groupby("molecule")["rr"].mean().reindex(x.index)
            diff = (x - y).to_numpy()
            lo, hi = evaluate.paired_bootstrap_ci(diff, random_state=config.RANDOM_STATE)
            print(f"{name} - {other} at v={v}: {diff.mean():+.4f} CI [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    main(*sys.argv[1:])
