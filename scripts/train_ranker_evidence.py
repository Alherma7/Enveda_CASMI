"""Evidence ranker (spec 2026-09-30, plan Task 6): out-of-fold CV, local filters and the final seed bag.

Trains LightGBM lambdarank on the Class-2 tables' rows with lib = 0 and not gated (the pinned ordering never moves
library-hit candidates, so the model never sees them), 5-fold by molecule over tuning + report_b + internal_val_np,
early stopping on the next fold, seeds averaged. Writes to <data>/results/:
  plumbing.json       formula scores through the pinned order must equal the formula (differing groups = 0)
  sources.csv         OOF ranker - formula per source panel (molecule-level paired CI)            [filter b]
  ablation.csv        the same without the frag_* features                                       [report c]
  by_formula_rank.csv gain split by the formula's rank of the truth                              [report d]
  class1.csv          Class-1 tables, OOF by the same folds                                      [filter e]
  report_a.csv        report A, final bag (single look, never used to choose)                    [report f]
and the final bag to models/ranker/ranker_evidence_s{seed}.txt (+ _check.parquet self-check files).

    python scripts/train_ranker_evidence.py                              # real run (user's terminal)
    python scripts/train_ranker_evidence.py --data data/processed/ranker --data-c1 data/processed/ranker_c1 \\
        --features base --seeds 1 --ablation-seeds 1 --no-save            # smoke on the old tables
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import bench, config, fpnet_data, ranker, ranker_eval  # noqa: E402
from src.ranker_features import EVIDENCE_FEATURES, FEATURES  # noqa: E402

TAU = 0.8
PARAMS = {"num_leaves": 63, "learning_rate": 0.03, "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1}
TRAIN_COHORTS = ("tuning", "report_b", "internal_val_np")
RANK_BINS = [("1", 1, 1), ("2-5", 2, 5), ("6-25", 6, 25), (">25 or absent", 26, np.inf)]


def seed_params(seed: int) -> dict:
    return {**PARAMS, "seed": seed, "bagging_seed": seed, "feature_fraction_seed": seed}


def load(directory: Path, cohorts) -> pd.DataFrame:
    parts = [pd.read_parquet(directory / f"{c}.parquet") for c in cohorts if (directory / f"{c}.parquet").exists()]
    return pd.concat(parts, ignore_index=True)


def trainable(frame: pd.DataFrame) -> np.ndarray:
    return (~frame["gated"].to_numpy(bool)) & (frame["lib"].to_numpy() == 0)


def oof(frame, folds, features, seeds, log):
    """OOF scores (fold k scored by models trained on the folds other than k and k+1, early-stopped on k+1) and the
    per-fold models (to score other tables by molecule fold)."""
    fold = frame["molecule"].map(folds).to_numpy()
    ok = trainable(frame)
    scores = np.zeros(len(frame))
    models, iters = {}, []
    n = max(folds.values()) + 1
    for k in range(n):
        v = (k + 1) % n
        tr, va, te = ok & (fold != k) & (fold != v), ok & (fold == v), fold == k
        models[k] = []
        for seed in seeds:
            m = ranker.train(frame[tr], features, valid=frame[va], params=seed_params(seed))
            iters.append(int(m.best_iteration))
            models[k].append(m)
        scores[te] = np.mean([ranker.predict(m, frame[te]) for m in models[k]], axis=0)
        log(f"fold {k}: {len(seeds)} seeds, iterations {iters[-len(seeds):]}")
    return scores, models, iters


def score_by_fold(frame, folds, models):
    fold = frame["molecule"].map(folds)
    scores = np.zeros(len(frame))
    for k, ms in models.items():
        te = (fold == k).to_numpy()
        if te.any():
            scores[te] = np.mean([ranker.predict(m, frame[te]) for m in ms], axis=0)
    return scores, fold.notna().to_numpy()


def keyed(frame, rr):
    """group RR -> Series indexed by (molecule, draw)."""
    md = frame.groupby("group")[["molecule", "draw"]].first().reindex(rr.index)
    return pd.Series(rr.to_numpy(), index=pd.MultiIndex.from_arrays([md["molecule"], md["draw"]]))


def delta_row(label, rr_model, rr_base):
    diff = (rr_model - rr_base.reindex(rr_model.index)).groupby(level=0).mean()
    d = ranker_eval.paired_delta(diff, pd.Series(0.0, index=diff.index))
    return {"slice": label, **d, "base_mrr": float(rr_base.groupby(level=0).mean().mean())}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_ev")
    parser.add_argument("--data-c1", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_c1_ev")
    parser.add_argument("--features", choices=("evidence", "base"), default="evidence")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--ablation-seeds", type=int, default=1)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)  # noqa: E731
    features = list(FEATURES) + (list(EVIDENCE_FEATURES) if args.features == "evidence" else [])
    no_frag = [f for f in features if not f.startswith("frag_")]
    seeds = list(range(args.seeds))
    out = args.data / "results"
    out.mkdir(parents=True, exist_ok=True)

    frame = load(args.data, TRAIN_COHORTS)
    folds = ranker_eval.assign_folds(frame["molecule"])
    log(f"train frame {len(frame):,} rows, {frame['group'].nunique():,} groups, {len(folds):,} molecules; "
        f"trainable rows {trainable(frame).sum():,}")
    cohorts = fpnet_data.load_cohorts()
    meta = pd.read_parquet(config.TRAIN_PARQUET, columns=["inchikey14", "ingest_lib"])
    iv = sorted(set(frame["molecule"]) - set(cohorts["tuning"]) - set(cohorts["report_b"]))
    source = bench.molecule_sources(meta, {"tuning": list(cohorts["tuning"]) + iv, "report_b": cohorts["report_b"],
                                           "report_a": cohorts["report_a"]})
    del meta

    formula = frame["formula_score"].to_numpy(np.float64)
    rr_formula = ranker_eval.group_rr(frame, formula, TAU)
    rr_pinned_formula = ranker_eval.group_rr(frame, formula, TAU, pinned=True)
    differing = int((rr_formula - rr_pinned_formula).abs().gt(1e-12).sum())
    (out / "plumbing.json").write_text(json.dumps({"groups": int(len(rr_formula)), "differing": differing}))
    log(f"plumbing control: {differing} differing groups (must be 0)")

    scores, models, iters = oof(frame, folds, features, seeds, log)
    rr_model = keyed(frame, ranker_eval.group_rr(frame, scores, TAU, pinned=True))
    rr_base = keyed(frame, rr_formula)
    mol_source = pd.Series(rr_model.index.get_level_values(0)).map(source).to_numpy()
    rows = [delta_row("all", rr_model, rr_base)]
    for src_name in sorted(pd.unique(mol_source[pd.notna(mol_source)])):
        sel = mol_source == src_name
        rows.append(delta_row(src_name, rr_model[sel], rr_base[sel]))
    pd.DataFrame(rows).to_csv(out / "sources.csv", index=False)
    log("sources:\n" + pd.DataFrame(rows).round(4).to_string(index=False))

    base_rank = np.where(rr_base > 0, np.round(1 / rr_base.where(rr_base > 0, 1)), np.inf)
    rank_rows = []
    for label, lo, hi in RANK_BINS:
        sel = (base_rank >= lo) & (base_rank <= hi)
        rank_rows.append({"formula_rank": label, "groups": int(sel.sum()),
                          "gain_sum_per_group": float((rr_model[sel] - rr_base[sel]).sum() / len(rr_base))})
    pd.DataFrame(rank_rows).to_csv(out / "by_formula_rank.csv", index=False)

    abl_scores, _m, _i = oof(frame, folds, no_frag, list(range(args.ablation_seeds)), log)
    rr_abl = keyed(frame, ranker_eval.group_rr(frame, abl_scores, TAU, pinned=True))
    pd.DataFrame([delta_row("all, no frag_*", rr_abl, rr_base), delta_row("all, with frag_* (same seeds as above)",
                                                                           rr_model, rr_base)]).to_csv(out / "ablation.csv", index=False)

    have_c1 = (args.data_c1 / "tuning.parquet").exists()
    if not have_c1:
        log(f"no Class-1 tables in {args.data_c1}: Class-1 filter and report A class 1 skipped (signal test)")
    c1_all = load(args.data_c1, ("tuning", "internal_val_np")) if have_c1 else None
    if have_c1:
        in_folds = c1_all["molecule"].isin(set(folds)).to_numpy()  # c1 molecules outside the Class-2 folds: no OOF model
        c1 = c1_all[in_folds].reset_index(drop=True)
        c1_scores, scored = score_by_fold(c1, folds, models)
        c1_model = keyed(c1, ranker_eval.group_rr(c1, c1_scores, TAU, pinned=True))
        c1_base = keyed(c1, ranker_eval.group_rr(c1, c1["formula_score"].to_numpy(np.float64), TAU))
        pd.DataFrame([delta_row("class1 tuning + internal_val_np (OOF)", c1_model, c1_base)]
                     ).assign(molecules_without_oof_model=int(c1_all.loc[~in_folds, "molecule"].nunique())).to_csv(out / "class1.csv", index=False)

    rounds = max(1, int(np.median(iters)))
    final = [ranker.train(frame[trainable(frame)], features, num_boost_round=rounds, params=seed_params(s)) for s in seeds]
    log(f"final bag: {len(final)} models x {rounds} rounds")
    ra_rows = []
    for label, directory in ((("report A class 2", args.data), ("report A class 1", args.data_c1)) if have_c1
                             else (("report A class 2", args.data),)):
        ra = load(directory, ("report_a",))
        s = np.mean([ranker.predict(m, ra) for m in final], axis=0)
        ra_rows.append(delta_row(label, keyed(ra, ranker_eval.group_rr(ra, s, TAU, pinned=True)),
                                 keyed(ra, ranker_eval.group_rr(ra, ra["formula_score"].to_numpy(np.float64), TAU))))
    pd.DataFrame(ra_rows).to_csv(out / "report_a.csv", index=False)
    log("report A (single look):\n" + pd.DataFrame(ra_rows).round(4).to_string(index=False))

    if not args.no_save:
        sample = load(args.data, ("report_a",)).head(500)
        for s, m in zip(seeds, final):
            path = ROOT / "models/ranker" / f"ranker_evidence_s{s}.txt"
            ranker.save(m, path)
            check = sample[features].copy()
            check["expected"] = ranker.predict(ranker.load(path), sample)
            check.to_parquet(path.with_name(path.stem + "_check.parquet"), index=False)
        log(f"saved {len(final)} models + self-checks to models/ranker/")
    (out / "run.json").write_text(json.dumps({"features": features, "seeds": seeds, "rounds": rounds,
                                              "cv_iterations": iters, "seconds": round(time.time() - t0)}))


if __name__ == "__main__":
    main()
