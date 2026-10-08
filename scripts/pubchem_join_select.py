"""PubChem join premise, step 1 (sheet docs/research/2026-10-08-pubchem-join-premise-sheet.md): per report A / B
molecule and query draw, the K PubChem-only structures FPNet likes best, to be added to the ranker tables as ordinary
candidates (`build_ranker_dataset.py --extra`).

Uses the fingerprints cached by `scripts/pubchem_channel_report.py` (data/processed/pubchem_channel/fp/<key>.npz: the
truth, then the tier's +-12 ppm window in tier order) and the draws / FPNet views of the ranker tables. One structure
per InChIKey first block; structures the metric would count as the molecule itself (same tautomer-canonical key) are
dropped, since they are not decoys.

    python scripts/pubchem_join_select.py [--limit N] [--workers 6]

Writes data/processed/pubchem_join/{extra_pool.parquet, extra_morgan.npy, extra_fpnet.npy, selection.parquet,
groups.parquet}. Report A has one query library, so its Class-1 tables
(`--condition class1`) use the same draws and the same selection.
"""
import argparse
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
# Only what the pool workers need: on Windows every worker re-imports this file, and importing torch here cost
# 2.3 GB of virtual memory per worker (11 workers exhausted the machine on 2026-10-08). The rest is imported in main().
from src import config, evaluate, poolbuild  # noqa: E402

TIER = ROOT / "data" / "external" / "pubchem" / "tier"
CACHE = config.DATA_PROCESSED_DIR / "pubchem_channel" / "fp"
OUT = config.DATA_PROCESSED_DIR / "pubchem_join"
K, CACHE_PPM, PPM, DRAWS = 50, 12.0, 8.5, 5
COHORTS = ("report_a", "report_b")


def describe(smiles: str):
    """(pool description, metric key) of a structure; (None, None) when RDKit cannot describe it."""
    desc = poolbuild.describe_structure(smiles)
    return (desc, evaluate.canonicalize_to_inchikey14(smiles)) if desc is not None else (None, None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="molecules per cohort (smoke test only)")
    parser.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 2) - 1)),
                        help="each worker reserves ~1.5 GB of virtual memory")
    args = parser.parse_args()
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)  # noqa: E731
    from src import pool as pool_mod

    pool = pool_mod.load_pool()
    stage1 = OUT / "_stage1.pkl"  # the selection loop, kept so a failure in the description step does not repeat it
    if stage1.exists() and not args.limit:
        with open(stage1, "rb") as handle:
            picks, group_rows, fp_of, smiles_of = pickle.load(handle)
        log(f"selection loop read from {stage1} ({len(fp_of):,} distinct PubChem-only structures)")
    else:
        picks, group_rows, fp_of, smiles_of = select(pool, args.limit, log)
        if not args.limit:
            OUT.mkdir(parents=True, exist_ok=True)
            with open(stage1, "wb") as handle:
                pickle.dump((picks, group_rows, fp_of, smiles_of), handle)

    selection = pd.DataFrame(picks, columns=["cohort", "molecule", "draw", "rank", "inchikey14", "score"])
    unique = sorted(fp_of)
    with Pool(args.workers) as workers:
        described = workers.map(describe, [smiles_of[k] for k in unique], chunksize=50)
        truths = sorted(set(selection["molecule"]))
        truth_metric = dict(zip(truths, workers.map(evaluate.canonicalize_to_inchikey14,
                                                     [pool.smiles[pool.row_of[k]] for k in truths], chunksize=10)))
    log(f"described {len(unique):,} structures")
    rows, morgan, fpnet_rows, metric_of, seen = [], [], [], {}, set()
    for k14, (desc, metric) in zip(unique, described):
        if desc is None or desc["inchikey14"] != k14 or k14 in seen:
            continue  # the largest fragment is another structure, or RDKit failed: not a usable candidate
        seen.add(k14)
        metric_of[k14] = metric
        rows.append({"inchikey14": k14, "smiles": desc["smiles"], "neutral_mass": desc["neutral_mass"], "source": "pubchem"})
        morgan.append(desc["fingerprint"])
        fpnet_rows.append(fp_of[k14])
    frame = pd.DataFrame(rows)
    order = np.argsort(frame["neutral_mass"].to_numpy(), kind="stable")
    frame = frame.iloc[order].reset_index(drop=True)

    usable = selection["inchikey14"].isin(seen).to_numpy()
    same = np.array([metric_of.get(k) is not None and metric_of.get(k) == truth_metric[m]
                     for k, m in zip(selection["inchikey14"], selection["molecule"])])
    log(f"selection rows {len(selection):,}: not describable {int((~usable).sum()):,}, the molecule itself for the metric "
        f"{int((usable & same).sum()):,} (in {selection.loc[usable & same, 'molecule'].nunique()} molecules)")
    selection = selection[usable & ~same].reset_index(drop=True)

    if not args.limit:
        frame.to_parquet(OUT / "extra_pool.parquet", index=False)
        np.save(OUT / "extra_morgan.npy", np.stack(morgan)[order])
        np.save(OUT / "extra_fpnet.npy", np.stack(fpnet_rows)[order])
        selection.to_parquet(OUT / "selection.parquet", index=False)
        pd.DataFrame(group_rows).to_parquet(OUT / "groups.parquet", index=False)
        log(f"wrote {OUT}")
    groups = pd.DataFrame(group_rows)
    passes = (groups["truth_fz"] > groups["kth_score"])
    print(groups.assign(passes=passes).groupby("cohort").agg(groups=("draw", "size"), n_window=("n_window", "median"),
                                                              selected=("n_selected", "median"), truth_in_top_k=("passes", "mean")).round(3))
    print(f"extra structures: {len(frame):,}")


def select(pool, limit, log):
    """The K best PubChem-only structures per molecule and draw: (picks, group rows, FPNet bits and SMILES per key)."""
    from build_ranker_dataset import SPEC_COLS, VIEWS, molecule_z
    from src import class2eval, data, features, fpnet, fpnet_data, pubchem_channel, ranker_data

    tier = pubchem_channel.PubChemTier(TIER)
    cohorts = fpnet_data.load_cohorts()
    meta = data.load_metadata(config.TRAIN_PARQUET)
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
    models = [(fpnet.load_checkpoint(path, "cpu")[0], view) for path, view in VIEWS]

    picks, group_rows, fp_of, smiles_of, key_cache = [], [], {}, {}, {}
    for cohort in COHORTS:
        key_set = set(cohorts[cohort])  # every cohort molecule: the draws must be those of the ranker tables
        keys = [k for k in cohorts[cohort] if k in pool.row_of and (CACHE / f"{k}.npz").exists()]
        if limit:
            keys = keys[: limit]
            key_set = set(keys)
        query_pool = meta.index[meta["inchikey14"].isin(key_set) & meta["ingest_lib"].isin(ranker_data.QUERY_LIBS[cohort])]
        z_of, target_of = {}, {}
        for d in range(DRAWS):
            q = data.load_rows_by_position(config.TRAIN_PARQUET, class2eval.sample_query_rows(meta, query_pool, counts, seed=d),
                                           columns=SPEC_COLS)
            q["molecule_id"] = q["inchikey14"]
            z, _views = molecule_z(models, q)
            q["nm"] = features.neutral_mass(q["precursor_mz"].to_numpy(), q["adduct"].to_numpy())
            for key, target in q.groupby("molecule_id")["nm"].median().items():
                if z.get(key) is not None and not np.isnan(target):
                    z_of[(key, d)], target_of[(key, d)] = np.asarray(z[key], dtype=np.float32), float(target)
            log(f"{cohort}: FPNet logits of draw {d}")
        for n, key in enumerate(keys, 1):
            cache = np.load(CACHE / f"{key}.npz")
            window = tier.window(float(pool.neutral_mass[pool.row_of[key]]), CACHE_PPM)
            if len(window) != len(cache["mass"]) - 1:
                raise ValueError(f"{key}: the tier window ({len(window)}) does not match the cache ({len(cache['mass']) - 1})")
            for d in range(DRAWS):
                z, target = z_of.get((key, d)), target_of.get((key, d))
                if z is None:
                    continue
                inside = np.flatnonzero((np.abs(cache["mass"][1:] - target) <= target * PPM / 1e6) & cache["ok"][1:])
                fp = np.unpackbits(cache["fp"][np.concatenate([[0], inside + 1])], axis=1, count=len(z)).astype(np.float32)
                scores = fp[1:] @ z
                kept = []
                for j in np.argsort(-scores, kind="stable"):
                    smiles = window[inside[j]]
                    if smiles not in key_cache:
                        key_cache[smiles] = pubchem_channel.plain_key(smiles)
                    k14 = key_cache[smiles]
                    if k14 is None or k14 in pool.row_of or any(k14 == other for other, _s in kept):
                        continue
                    kept.append((k14, float(scores[j])))
                    if k14 not in fp_of:
                        fp_of[k14], smiles_of[k14] = cache["fp"][inside[j] + 1].copy(), smiles
                    if len(kept) == K:
                        break
                picks += [(cohort, key, d, rank, k14, score) for rank, (k14, score) in enumerate(kept, 1)]
                group_rows.append({"cohort": cohort, "molecule": key, "draw": d, "target": target, "n_window": len(inside),
                                   "truth_fz": float(fp[0] @ z), "n_selected": len(kept),
                                   "kth_score": kept[-1][1] if len(kept) == K else -np.inf})
            if n % 50 == 0 or n == len(keys):
                log(f"{cohort}: {n}/{len(keys)} molecules, {len(fp_of):,} distinct PubChem-only structures so far")
    return picks, group_rows, fp_of, smiles_of


if __name__ == "__main__":
    main()
