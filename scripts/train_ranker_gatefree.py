"""Gate-free ranker (spec 2026-10-01, 3.5 / 3.7): regime-weighted OOF CV, local filters and the final seed bag.

Trains LightGBM lambdarank on ALL candidate rows (no gate, no lib = 0 filter) of Class-2 groups (tuning, report_b,
internal_val_np) and Class-1 groups (tuning, internal_val_np from ranker_gf_c1; class1_tims from ranker_gf_c1t),
5 folds by molecule, group weights so that Class-1 groups carry --c1-share of the total weight (default 16:45).
Model order = score only (`group_rr(free=True)`); formula baseline = the shipped gate order. Writes <data>/results/:
  plumbing.json     formula_score through the free order vs the gated formula: differing groups (gated ones expected)
  regimes.csv       OOF ranker - formula per regime (class2, class1_np, class1_tims), molecule-level paired CI [filter 3]
  lib_response.csv  class1_tims OOF: mean score by lib bin within max_lib bins                               [filter 4]
  report_a.csv      final bag on report A, A2 and A1, split by the formula's top-1 having a library hit       [filter 5]
  run.json          features, weights, rounds, CV iterations, filter verdicts

    python scripts/train_ranker_gatefree.py                                 # real run
    python scripts/train_ranker_gatefree.py --data <c2> --data-c1 <c1> --data-c1t <c1t> --seeds 1 --no-save   # smoke

`--with-report-a` (second-engine sheet 2026-10-06, stage 1): report A's Class-2 and Class-1 groups join the training
frame as regimes class2_report_a / class1_report_a, so each report-A molecule is scored only by the fold models that
never saw it. Results go to results_with_ra/; report_a.csv is then that out-of-fold reading (same slices), oof_groups.parquet
holds the per-group RR of ranker and formula, and no model is saved (report A is no longer an independent judge).
oof_rows_report_{a,b}.parquet hold the candidate rows of those cohorts with their out-of-fold score.
`--final-bag --save-as <stem>` then also trains the seed bag on every group, report A included, and saves it as
models/ranker/<stem>_s<seed>.txt for an LB probe.

`--isdb` (same sheet, ISDB step 2): tables built with `build_ranker_dataset.py --isdb` (default dirs ranker_gfi*); the
ISDB block is derived from their `isdb_sim` column and joins the features. `--isdb-control` reads the same tables and
leaves the block out (the like-for-like ranker, which must reproduce the ranker_gf numbers).

`--save-folds` (PubChem join sheet 2026-10-08): also writes <results>/fold_models/fold<k>_s<seed>.txt and folds.json
(molecule -> fold), so other candidate lists of the same molecules can be scored by models that never saw them.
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
from src import config, metric_labels, ranker, ranker_data, ranker_eval  # noqa: E402
from src.ranker_features import EV2_FEATURES, EVIDENCE_FEATURES, FEATURES, ISDB_FEATURES, LIBAGG_FEATURES  # noqa: E402

TAU = 0.8
PARAMS = {"num_leaves": 63, "learning_rate": 0.03, "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1,
          "min_data_in_leaf": 40, "lambdarank_truncation_level": 30}
LIB_BINS = [0.0, 1e-9, 0.3, 0.5, 0.65, 0.8, 0.9, 1.01]


def seed_params(seed: int) -> dict:
    return {**PARAMS, "seed": seed, "bagging_seed": seed, "feature_fraction_seed": seed}


def load(directory: Path, cohorts, regime: str) -> pd.DataFrame | None:
    parts = [pd.read_parquet(directory / f"{c}.parquet").assign(cohort=c) for c in cohorts
             if (directory / f"{c}.parquet").exists()]
    if not parts:
        return None
    frame = pd.concat(parts, ignore_index=True)
    frame["regime"] = regime
    return frame


def stack(frames) -> pd.DataFrame:
    """Concatenate tables with globally unique, contiguous group ids."""
    out, offset = [], 0
    for f in frames:
        f = f.copy()
        codes, _ = pd.factorize(f["group"])
        f["group"] = codes + offset
        offset += int(codes.max()) + 1
        out.append(f)
    return pd.concat(out, ignore_index=True)


def add_weights(frame: pd.DataFrame, c1_share: float) -> pd.DataFrame:
    """Per-row weight constant within a group: total Class-1 weight / total weight = c1_share."""
    groups = frame.groupby("group")["regime"].first()
    is_c1 = groups.str.startswith("class1")
    n1, n2 = int(is_c1.sum()), int((~is_c1).sum())
    w1 = c1_share / (1 - c1_share) * n2 / max(n1, 1)
    frame["w"] = frame["group"].map(pd.Series(np.where(is_c1, w1, 1.0), index=groups.index)).to_numpy()
    return frame


def keyed(frame, rr):
    md = frame.groupby("group")[["molecule", "regime"]].first().reindex(rr.index)
    return pd.DataFrame({"rr": rr.to_numpy(), "molecule": md["molecule"].to_numpy(), "regime": md["regime"].to_numpy()})


def delta(model: pd.DataFrame, base: pd.DataFrame, label: str) -> dict:
    a = model.groupby("molecule")["rr"].mean()
    b = base.groupby("molecule")["rr"].mean()
    return {"slice": label, **ranker_eval.paired_delta(a, b), "base_mrr": float(b.mean())}


def formula_top_has_lib(frame: pd.DataFrame) -> pd.Series:
    """Per group: does the gated formula's top candidate have a library hit?"""
    top_lib = {}
    for g, part in frame.groupby("group", sort=False):
        order = ranker.order_candidates(part["formula_score"].to_numpy(), part["lib"].to_numpy(), TAU,
                                        part["mass_error_da"].to_numpy())
        top_lib[g] = part["lib"].to_numpy()[order[0]] > 0
    return pd.Series(top_lib)


def libhit_rows(m_rr, b_rr, libhit, label: str) -> list:
    rows = [delta(m_rr, b_rr, label)]
    if libhit.any():
        rows.append(delta(m_rr[libhit], b_rr[libhit], f"{label}, formula top-1 has a library hit"))
    if (~libhit).any():
        rows.append(delta(m_rr[~libhit], b_rr[~libhit], f"{label}, no library hit at top-1"))
    return rows


def oof(frame, folds, features, seeds, log, save_dir=None):
    fold = frame["molecule"].map(folds).to_numpy()
    scores = np.zeros(len(frame))
    iters = []
    n = max(folds.values()) + 1
    for k in range(n):
        v = (k + 1) % n
        tr, va, te = (fold != k) & (fold != v), fold == v, fold == k
        ms = [ranker.train(frame[tr], features, valid=frame[va], params=seed_params(s), weight_col="w") for s in seeds]
        iters += [int(m.best_iteration) for m in ms]
        if save_dir is not None:
            for s, m in zip(seeds, ms):
                ranker.save(m, save_dir / f"fold{k}_s{s}.txt")
        scores[te] = np.mean([ranker.predict(m, frame[te]) for m in ms], axis=0)
        log(f"fold {k}: iterations {iters[-len(seeds):]}")
    return scores, iters


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=None, help="default ranker_gf, or ranker_gfi with --isdb")
    parser.add_argument("--data-c1", type=Path, default=None)
    parser.add_argument("--data-c1t", type=Path, default=None)
    parser.add_argument("--isdb", action="store_true", help="ISDB tables and the ISDB feature block")
    parser.add_argument("--isdb-control", action="store_true", help="ISDB tables without the ISDB block")
    parser.add_argument("--c1-share", type=float, default=16 / 61, help="Class-1 share of total group weight (16:45)")
    parser.add_argument("--seeds", type=int, default=5, help="final bag size")
    parser.add_argument("--oof-seeds", type=int, default=2, help="seeds per fold in the OOF CV (time: ~3 M rows)")
    parser.add_argument("--tag", default="", help="suffix of the results dir (sensitivity runs)")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--with-report-a", action="store_true", help="report A inside the folds, read out-of-fold")
    parser.add_argument("--final-bag", action="store_true",
                        help="with --with-report-a: also train and save the bag on every group (LB probe, no local judge)")
    parser.add_argument("--save-folds", action="store_true", help="keep the fold models and the fold of each molecule")
    parser.add_argument("--save-as", default="ranker_gatefree", help="file stem of the saved bag in models/ranker/")
    parser.add_argument("--metric-labels", type=Path, default=None,
                        help="metric_twins.parquet (scripts/build_metric_twins.py): twins of the answer count as correct "
                             "in every reading (sheet 2026-10-20-metric-labels)")
    parser.add_argument("--metric-train", action="store_true",
                        help="with --metric-labels: also train on the metric labels (default: train on the plain ones)")
    parser.add_argument("--ev2", action="store_true",
                        help="also the second evidence block (tables built with --ev2; sheet 2026-10-20-ranker-feature-families)")
    parser.add_argument("--seed-offset", type=int, default=0, help="OOF seeds = offset + range(--oof-seeds) (seed control)")
    parser.add_argument("--dump-rows", action="store_true",
                        help="also write oof_rows_all.parquet (every candidate row with its out-of-fold score) and "
                             "folds.json (test-propagation sheet 2026-10-28)")
    args = parser.parse_args(argv)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)  # noqa: E731
    base = "ranker_gfi" if args.isdb or args.isdb_control else "ranker_gf"
    args.data = args.data or config.DATA_PROCESSED_DIR / base
    args.data_c1 = args.data_c1 or config.DATA_PROCESSED_DIR / f"{base}_c1"
    args.data_c1t = args.data_c1t or config.DATA_PROCESSED_DIR / f"{base}_c1t"
    features = list(FEATURES + EVIDENCE_FEATURES + LIBAGG_FEATURES + (EV2_FEATURES if args.ev2 else ())
                    + (ISDB_FEATURES if args.isdb else ()))
    seeds = list(range(args.seeds))
    out = args.data / f"results{args.tag or ('_with_ra' if args.with_report_a else '')}"
    out.mkdir(parents=True, exist_ok=True)

    parts = [load(args.data, ("tuning", "report_b", "internal_val_np"), "class2"),
             load(args.data_c1, ("tuning", "internal_val_np"), "class1_np"),
             load(args.data_c1t, ("class1_tims",), "class1_tims")]
    if args.with_report_a:
        parts += [load(args.data, ("report_a",), "class2_report_a"), load(args.data_c1, ("report_a",), "class1_report_a")]
    frame = add_weights(stack([p for p in parts if p is not None]), args.c1_share)
    if args.isdb:
        frame = ranker_data.add_isdb_features(frame)
    train_frame = frame  # labels the models learn from; `frame` holds the labels every reading uses
    if args.metric_labels is not None:
        before = int(frame["label"].sum())
        label = metric_labels.relabel(frame[["molecule", "candidate", "label"]], pd.read_parquet(args.metric_labels))
        frame = frame.copy(deep=False)  # shares the feature columns with train_frame; only the label is new
        frame["label"] = label["label"].to_numpy()
        if args.metric_train:
            train_frame = frame
        log(f"metric labels: {int(frame['label'].sum()) - before:,} twin rows correct in the readings, "
            f"{'also' if args.metric_train else 'not'} in training")
    folds = ranker_eval.assign_folds(frame["molecule"])
    log(f"{len(frame):,} rows, {frame['group'].nunique():,} groups, {len(folds):,} molecules; "
        f"groups per regime {frame.groupby('regime')['group'].nunique().to_dict()}")

    formula = frame["formula_score"].to_numpy(np.float64)
    rr_formula = ranker_eval.group_rr(frame, formula, TAU)
    rr_free_formula = ranker_eval.group_rr(frame, formula, TAU, free=True)
    has_gated = frame.groupby("group")["gated"].any().reindex(rr_formula.index).to_numpy(bool)
    differing = (rr_formula - rr_free_formula).abs().gt(1e-12).to_numpy()
    plumbing = {"groups": int(len(rr_formula)), "differing_without_gated": int((differing & ~has_gated).sum()),
                "differing_with_gated": int((differing & has_gated).sum())}
    (out / "plumbing.json").write_text(json.dumps(plumbing))
    log(f"plumbing: {plumbing} (differing_without_gated must be 0)")

    fold_dir = None
    if args.save_folds:
        fold_dir = out / "fold_models"
        fold_dir.mkdir(exist_ok=True)
        (out / "folds.json").write_text(json.dumps(folds))
    oof_seeds = [args.seed_offset + s for s in range(args.oof_seeds)]
    scores, iters = oof(train_frame, folds, features, oof_seeds, log, fold_dir)
    if args.dump_rows:
        keep = [c for c in ("group", "cohort", "molecule", "regime", "draw", "candidate", "label", "lib",
                            "mass_error_da", "isdb_sim") if c in frame.columns]
        rows = frame[keep].copy()
        rows["score"] = scores
        rows.to_parquet(out / "oof_rows_all.parquet", index=False)
        (out / "folds.json").write_text(json.dumps(folds))
        log(f"dumped {len(rows):,} out-of-fold rows and the folds")
    model_rr = keyed(frame, ranker_eval.group_rr(frame, scores, TAU, free=True))
    base_rr = keyed(frame, rr_formula)
    rows = [delta(model_rr, base_rr, "all")]
    for regime in ("class2", "class1_np", "class1_tims", "class2_report_a", "class1_report_a"):
        sel = (model_rr["regime"] == regime).to_numpy()
        if sel.any():
            rows.append(delta(model_rr[sel], base_rr[sel], regime))
    regimes = pd.DataFrame(rows)
    regimes.to_csv(out / "regimes.csv", index=False)
    log("regimes (OOF ranker - formula):\n" + regimes.round(4).to_string(index=False))

    c1t = (frame["regime"] == "class1_tims").to_numpy()
    resp = pd.DataFrame({"score": scores[c1t], "lib": frame.loc[c1t, "lib"].to_numpy(),
                         "max_lib": frame.loc[c1t, "max_lib"].to_numpy()})
    resp["lib_bin"] = pd.cut(resp["lib"], LIB_BINS, right=False)
    resp["max_lib_bin"] = pd.cut(resp["max_lib"], [0, 0.5, 0.8, 1.01], right=False)
    table = resp.groupby(["max_lib_bin", "lib_bin"], observed=True)["score"].agg(["mean", "size"]).reset_index()
    table.to_csv(out / "lib_response.csv", index=False)
    log("class1_tims library response (OOF score by lib bin):\n" + table.round(3).to_string(index=False))

    rounds = max(1, int(np.median(iters)))
    ra_rows, final = [], []
    if args.with_report_a:
        libhit_all = formula_top_has_lib(frame[frame["regime"].str.endswith("report_a")])
        for label, regime in (("A2 (class 2)", "class2_report_a"), ("A1 (class 1)", "class1_report_a")):
            sel = (model_rr["regime"] == regime).to_numpy()
            if sel.any():
                libhit = libhit_all.reindex(rr_formula.index[sel]).to_numpy(bool)
                ra_rows += libhit_rows(model_rr[sel], base_rr[sel], libhit, label)
        groups = pd.DataFrame({"group": rr_formula.index, "molecule": model_rr["molecule"], "regime": model_rr["regime"],
                               "rr_ranker": model_rr["rr"], "rr_formula": base_rr["rr"]})
        groups.to_parquet(out / "oof_groups.parquet", index=False)
        in_ra = frame["regime"].str.endswith("report_a").to_numpy()
        rows = frame.loc[in_ra, ["group", "molecule", "regime", "label", "gated", "mass_error_da", *features]].copy()
        rows["score"] = scores[in_ra]
        rows.to_parquet(out / "oof_rows_report_a.parquet", index=False)  # candidate level, to read the failures
        in_rb = ((frame["regime"] == "class2") & (frame["cohort"] == "report_b")).to_numpy()
        rows = frame.loc[in_rb, ["group", "molecule", "regime", "label", "gated", "mass_error_da", *features]].copy()
        rows["score"] = scores[in_rb]
        rows.to_parquet(out / "oof_rows_report_b.parquet", index=False)  # ICEBERG sheet 2026-10-08, step 0
        if args.final_bag:
            final = [ranker.train(train_frame, features, num_boost_round=rounds, params=seed_params(s), weight_col="w")
                     for s in seeds]
            log(f"final bag on every group, report A included: {len(final)} x {rounds} rounds")
    else:
        if args.metric_labels is not None:
            raise SystemExit("--metric-labels needs --with-report-a (the single-look report A reading is not relabelled)")
        final = [ranker.train(frame, features, num_boost_round=rounds, params=seed_params(s), weight_col="w") for s in seeds]
        log(f"final bag: {len(final)} x {rounds} rounds")
        for label, directory in (("A2 (class 2)", args.data), ("A1 (class 1)", args.data_c1)):
            ra = load(directory, ("report_a",), "report_a")
            if ra is None:
                continue
            if args.isdb:
                ra = ranker_data.add_isdb_features(ra)
            s = np.mean([ranker.predict(m, ra) for m in final], axis=0)
            gr = ranker_eval.group_rr(ra, s, TAU, free=True)
            m_rr = keyed(ra, gr)
            b_rr = keyed(ra, ranker_eval.group_rr(ra, ra["formula_score"].to_numpy(np.float64), TAU))
            libhit = formula_top_has_lib(ra).reindex(gr.index).to_numpy(bool)  # aligned with m_rr / b_rr rows
            ra_rows += libhit_rows(m_rr, b_rr, libhit, label)
    report = pd.DataFrame(ra_rows)
    report.to_csv(out / "report_a.csv", index=False)
    log(f"report A ({'out-of-fold' if args.with_report_a else 'single look'}):\n" + report.round(4).to_string(index=False))

    reg = regimes.set_index("slice")
    a1 = report.set_index("slice")["mean"].get("A1 (class 1)", np.nan) if len(report) else np.nan
    verdict = {"plumbing": plumbing["differing_without_gated"] == 0,
               "class1_tims_ok": bool(reg.loc["class1_tims", "mean"] >= -0.005) if "class1_tims" in reg.index else False,
               "class2_gain": bool(reg.loc["class2", "ci_low"] > 0) if "class2" in reg.index else False,
               "a1_ok": bool(a1 >= -0.005)}
    verdict["submit"] = all(verdict.values())
    log(f"filters: {verdict}")

    if not args.no_save and final:
        sample = load(args.data, ("report_a",), "report_a").head(500)
        if args.isdb:
            sample = ranker_data.add_isdb_features(sample)
        for s, m in zip(seeds, final):
            path = ROOT / "models/ranker" / f"{args.save_as}_s{s}.txt"
            ranker.save(m, path)
            check = sample[features].copy()
            check["expected"] = ranker.predict(ranker.load(path), sample)
            check.to_parquet(path.with_name(path.stem + "_check.parquet"), index=False)
        log(f"saved {len(final)} models + self-checks to models/ranker/")
    (out / "run.json").write_text(json.dumps({"features": features, "seeds": seeds, "rounds": rounds,
                                              "c1_share": args.c1_share, "oof_seeds": oof_seeds,
                                              "metric_labels": str(args.metric_labels) if args.metric_labels else None,
                                              "metric_train": args.metric_train,
                                              "cv_iterations": iters,
                                              "filters": verdict, "with_report_a": args.with_report_a,
                                              "seconds": round(time.time() - t0)}))


if __name__ == "__main__":
    main()
