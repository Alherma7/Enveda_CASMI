"""PubChemLite in the pool: local readings of steps 0 and 1 (sheet docs/research/2026-11-13-pubchemlite-pool-sheet.md).

Arms, paired by molecule (current pool vs pool + PubChemLite), with the v43 order: z(ranker) + 0.25 z(ISDB) +
0.15 popularity, gate-free ranking:
- A2 / A1 / B2: report A (class 2 and class 1 tables) and report B, scored OUT OF FOLD. Both arms are built on THIS
  machine (code review 2026-11-13, B1: the shipped tables were built on Windows and a Mac recompute differs in ~1 % of
  groups): the current-pool arm from ranker_gfi_mac / ranker_gfi_c1_mac (same build commands without --pool-extra).
  Its NOTIMS fold-model scores are compared with the saved Windows OOF scores as information only; the pool rows of the
  two arms must have identical non-relative features (hard check). The current-pool arm uses the NOTIMS fold models
  (results_notims_0.615_folds, which reproduce the saved OOF scores on the Windows tables exactly); the PubChemLite arm
  uses the same fold models (step 0) or the retrained ones (step 1, --pcl-folds, same folds.json required).
- E: cohort e180 with the final bag (NOTIMS, or --pcl-bag in step 1).
- mix A = 0.83 A2 + 0.17 A1 per molecule, as on 2026-10-02.
Variants of the PubChemLite arm: `v43` (decides); `no_pop_new` (popularity 0 on the new rows); `no_isdb` (both arms
without the ISDB term); `anchored` (step 0 only: pool candidates keep the features of the current-pool table, only the
new rows are new; separates "decoys beat the truth" from "recomputed relative features").
Benefit cohort (informative): RR of the truth in ranker_gfi_pclb with the final bag; 0 with the current pool.

    python scripts/pcl_pool_step0.py                                   # step 0
    python scripts/pcl_pool_step0.py --step 1 --pcl-folds DIR --pcl-bag ranker_gf_ra_notims_pcl_0.615   # step 1
    python scripts/pcl_pool_step0.py --step 2 --tag pclf5 --extra-dir data/processed/pubchemlite_pool_f5   # attempt 2

Attempt 2 (sheet docs/research/2026-11-14-pcl-subset-f5-sheet.md): the F5 subset tables (<table>_pclf5), the CURRENT
ranker (NOTIMS folds and bag, no retraining), the step-1 vetoes applied to the pre-registered order `no_pop_new`; E and
the benefit cohort are also read with `no_pop_new`, the benefit truth counting as a new row (popularity 0: on the test
it would arrive through PubChemLite, screening 2026-11-14).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import channel2, config, evaluate, popularity, ranker, ranker_eval, simlib  # noqa: E402

P = config.DATA_PROCESSED_DIR
TAU = 0.8
ISDB_U, POP_W, MIX_C2 = 0.25, 0.15, 0.83
NOTIMS_FOLDS = P / "ranker_gfi" / "results_notims_0.615_folds"
NOTIMS_SAVED = P / "ranker_gfi" / "results_with_ra_notims_0.615"
NOTIMS_BAG = [ROOT / "models" / "ranker" / f"ranker_gf_ra_notims_0.615_s{i}.txt" for i in range(5)]
BASE = {"data": P / "ranker_gfi_mac", "data_c1": P / "ranker_gfi_c1_mac", "e180": P / "ranker_gfi_e180"}  # e180: Mac-built
WINDOWS = {"data": P / "ranker_gfi", "data_c1": P / "ranker_gfi_c1"}
SAME = ("lib", "fp_raw", "analog_score", "frag_score", "mass_error_da", "isdb_sim")  # do not depend on the other rows
MIN_BENEFIT = 100
POP_FILES = [P / "popularity" / "pool_popularity.parquet", P / "popularity_pcl" / "pool_popularity.parquet"]
# label, table file, directory key, saved OOF rows file, regime of the saved rows
SLICES = (("A2", "report_a.parquet", "data", "oof_rows_report_a.parquet", "class2_report_a"),
          ("A1", "report_a.parquet", "data_c1", "oof_rows_report_a.parquet", "class1_report_a"),
          ("B2", "report_b.parquet", "data", "oof_rows_report_b.parquet", "class2"))
VETO = {0: {"mix A": -0.03, "A1": -0.005, "B2": -0.005},
        1: {"mix A": -0.03, "A1": -0.005, "B2": -0.010, "E": -0.010},
        2: {"mix A": -0.03, "A1": -0.005, "B2": -0.010, "E": -0.010}}
DECIDES = {0: "v43", 1: "v43", 2: "no_pop_new"}  # step 1's choice between the two was made by its own rule (sheet)


def fold_scores(frame: pd.DataFrame, fold_dir: Path) -> np.ndarray:
    """Out-of-fold scores: each molecule by the 2 seed models of the fold it was held out of (as `oof()`)."""
    folds = json.loads((fold_dir / "folds.json").read_text())
    fold = frame["molecule"].map(folds)
    if fold.isna().any():
        raise ValueError(f"{int(fold.isna().sum())} rows of molecules outside the folds of {fold_dir}")
    fold = fold.to_numpy(np.int64)
    out = np.full(len(frame), np.nan)
    for k in np.unique(fold):
        sel = fold == k
        models = sorted((fold_dir / "fold_models").glob(f"fold{k}_s*.txt"))
        if not models:
            raise FileNotFoundError(f"no fold-{k} models in {fold_dir}")
        out[sel] = np.mean([ranker.predict(ranker.load(m), frame[sel]) for m in models], axis=0)
    return out


def bag_scores(frame: pd.DataFrame, paths) -> np.ndarray:
    return ranker.predict(ranker.load_bag(paths), frame)


def order_scores(frame: pd.DataFrame, score: np.ndarray, isdb_u: float, pop: np.ndarray) -> np.ndarray:
    """The v43 order within each group: z(score) + isdb_u * z(ISDB) + POP_W * popularity (`channel2` / kernel)."""
    isdb = frame["isdb_sim"].to_numpy(np.float64)
    out, start = np.empty(len(frame)), 0
    for size in ranker.group_sizes(frame["group"].to_numpy()):
        part = slice(start, start + size)
        out[part] = channel2.standardize(score[part]) + (isdb_u * simlib.zscore(isdb[part]) if isdb_u else 0.0)
        start += size
    return out + POP_W * pop


def molecule_rr(frame: pd.DataFrame, scores: np.ndarray) -> pd.Series:
    rr = ranker_eval.group_rr(frame, scores, TAU, free=True)
    molecule = frame.groupby("group")["molecule"].first().reindex(rr.index).to_numpy()
    return rr.groupby(molecule).mean()


def delta(new: pd.Series, old: pd.Series) -> pd.Series:
    """Per molecule, new - old; a molecule missing from one arm has its truth outside the candidates there (RR 0)."""
    keys = new.index.union(old.index)
    return new.reindex(keys, fill_value=0.0) - old.reindex(keys, fill_value=0.0)


def summary(diff: pd.Series) -> dict:
    values = diff.to_numpy(np.float64)
    low, high = evaluate.paired_bootstrap_ci(values, random_state=config.RANDOM_STATE)
    return {"mean": float(values.mean()), "ci_low": float(low), "ci_high": float(high), "n": int(len(values))}


def check_pairing(base: pd.DataFrame, pcl: pd.DataFrame, extra_keys: set, label: str) -> dict:
    """Same (molecule, draw) groups in both arms, and the pool rows' non-relative features identical."""
    groups_b = set(map(tuple, base[["molecule", "draw"]].drop_duplicates().to_numpy()))
    groups_p = set(map(tuple, pcl[["molecule", "draw"]].drop_duplicates().to_numpy()))
    if groups_b != groups_p:
        raise SystemExit(f"{label}: (molecule, draw) groups differ between arms ({len(groups_b ^ groups_p)})")
    key = ["molecule", "draw", "candidate"]
    pool_rows = pcl.loc[~pcl["candidate"].isin(extra_keys).to_numpy(), key + list(SAME)]
    merged = pool_rows.merge(base[key + list(SAME)], on=key, how="outer", suffixes=("_p", "_b"), indicator=True)
    if not (merged["_merge"] == "both").all():
        raise SystemExit(f"{label}: pool candidate rows differ between arms ({int((merged['_merge'] != 'both').sum())})")
    worst = {c: float(np.nanmax(np.abs(merged[f"{c}_p"].to_numpy(np.float64) - merged[f"{c}_b"].to_numpy(np.float64))))
             if len(merged) else 0.0 for c in SAME}
    # float32 dot products over different row blocks differ in the last digits (fp_raw ~300: up to ~2e-4)
    bad = [c for c in SAME if not np.allclose(merged[f"{c}_p"].to_numpy(np.float64), merged[f"{c}_b"].to_numpy(np.float64),
                                              rtol=1e-5, atol=1e-3, equal_nan=True)]
    if bad:
        raise SystemExit(f"{label}: pool rows' features differ between arms: {worst}")
    return worst


def anchored(pcl: pd.DataFrame, base: pd.DataFrame, extra_keys: set, features: list) -> pd.DataFrame:
    """The PubChemLite table with every pool candidate's features taken from the current-pool table."""
    key = ["molecule", "draw", "candidate"]
    old = base[key + features].drop_duplicates(key)
    merged = pcl[key].merge(old, on=key, how="left")
    is_pool = ~pcl["candidate"].isin(extra_keys).to_numpy()
    missing = is_pool & merged[features[0]].isna().to_numpy()
    if missing.any():
        raise ValueError(f"{int(missing.sum())} pool candidate rows missing from the current-pool table")
    out = pcl.copy()
    for column in features:
        values = out[column].to_numpy().copy()
        values[is_pool] = merged.loc[is_pool, column].to_numpy()
        out[column] = values
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--tag", default="pcl", help="suffix of the enlarged-pool tables (build_ranker_dataset --pool-tag)")
    parser.add_argument("--extra-dir", type=Path, default=P / "pubchemlite_pool",
                        help="the --pool-extra directory those tables were built with; outputs are written there")
    parser.add_argument("--pcl-folds", type=Path, default=None, help="step 1: results dir with the retrained fold models")
    parser.add_argument("--pcl-bag", default=None, help="step 1: file stem of the retrained final bag in models/ranker/")
    args = parser.parse_args()
    if args.step == 1 and (args.pcl_folds is None or args.pcl_bag is None):
        parser.error("--step 1 needs --pcl-folds and --pcl-bag")
    if args.step == 2 and (args.pcl_folds or args.pcl_bag or args.tag == "pcl"):
        parser.error("--step 2 uses the current ranker on a subset's tables: no --pcl-folds/--pcl-bag, a --tag other than pcl")
    pcl_dirs = {k: P / f"{name}_{args.tag}" for k, name in
                (("data", "ranker_gfi"), ("data_c1", "ranker_gfi_c1"), ("e180", "ranker_gfi_e180"))}
    benefit_file = P / f"ranker_gfi_{args.tag}b" / "pcl_benefit.parquet"
    for d in [*pcl_dirs.values(), benefit_file.parent]:
        stamp = d / "pool_extra.txt"
        if stamp.exists() and Path(stamp.read_text().strip()).resolve() != args.extra_dir.resolve():
            raise SystemExit(f"{d} was built with --pool-extra {stamp.read_text().strip()}, not {args.extra_dir}")
        if args.step == 2 and not stamp.exists():  # E and benefit are not protected by check_pairing
            raise SystemExit(f"{d}: no pool_extra.txt (build it with --pool-extra {args.extra_dir})")
    if args.pcl_folds is not None and (json.loads((args.pcl_folds / "folds.json").read_text())
                                       != json.loads((NOTIMS_FOLDS / "folds.json").read_text())):
        raise SystemExit("the retrained fold assignment differs from NOTIMS (exclusions must stay unchanged)")
    pcl_folds = args.pcl_folds or NOTIMS_FOLDS
    pcl_bag = ([ROOT / "models" / "ranker" / f"{args.pcl_bag}_s{i}.txt" for i in range(5)] if args.pcl_bag
               else NOTIMS_BAG)
    features = json.loads((NOTIMS_SAVED / "run.json").read_text())["features"]
    extra_keys = set(pd.read_parquet(args.extra_dir / "extra_pool.parquet", columns=["inchikey14"])["inchikey14"])
    pop_map = {}
    for path in POP_FILES:
        if not path.exists():
            raise SystemExit(f"missing {path} (scripts/build_pubchem_popularity.py --extra-pool ... --out "
                             f"data/processed/popularity_pcl)")
        pop_map.update(popularity.load(path))

    def pop_of(frame, zero_new=False, zero_truth=False):
        p = frame["candidate"].map(pop_map).fillna(0.0).to_numpy(np.float64).copy()
        if zero_new:
            p[frame["candidate"].isin(extra_keys).to_numpy()] = 0.0
        if zero_truth:  # benefit cohort: its truth is a train pool row, but on the test it would be a new row
            p[frame["label"].to_numpy() == 1] = 0.0
        return p

    rows, deltas, info = [], {}, {}
    for label, file, source, saved_file, regime in SLICES:
        base = pd.read_parquet(BASE[source] / file)
        pcl = pd.read_parquet(pcl_dirs[source] / file)
        base_score = fold_scores(base, NOTIMS_FOLDS)
        same = check_pairing(base, pcl, extra_keys, label)
        windows = pd.read_parquet(WINDOWS[source] / file)
        win_score = fold_scores(windows, NOTIMS_FOLDS)
        saved = pd.read_parquet(NOTIMS_SAVED / saved_file)
        saved = saved[saved["regime"] == regime]
        if len(saved) != len(windows) or not np.allclose(saved["score"].to_numpy(), win_score, atol=1e-6):
            raise SystemExit(f"{label}: fold models do not reproduce the saved NOTIMS OOF scores")
        win_rr = molecule_rr(windows, order_scores(windows, win_score, ISDB_U, pop_of(windows)))
        pcl_score = fold_scores(pcl, pcl_folds)
        ref = molecule_rr(base, order_scores(base, base_score, ISDB_U, pop_of(base)))
        variants = {
            "v43": (ref, molecule_rr(pcl, order_scores(pcl, pcl_score, ISDB_U, pop_of(pcl)))),
            "no_pop_new": (ref, molecule_rr(pcl, order_scores(pcl, pcl_score, ISDB_U, pop_of(pcl, zero_new=True)))),
            "no_isdb": (molecule_rr(base, order_scores(base, base_score, 0.0, pop_of(base))),
                        molecule_rr(pcl, order_scores(pcl, pcl_score, 0.0, pop_of(pcl)))),
        }
        if args.step == 0:
            anch = anchored(pcl, base, extra_keys, features)
            variants["anchored"] = (ref, molecule_rr(anch, order_scores(anch, fold_scores(anch, pcl_folds), ISDB_U,
                                                                        pop_of(anch))))
        for name, (old, new) in variants.items():
            d = delta(new, old)
            deltas[(label, name)] = d
            rows.append({"slice": label, "variant": name, **summary(d), "reference_mrr": float(old.mean())})
        groups_old = base.groupby("group").size()
        groups_new = pcl.groupby("group").size()
        mac_rr = variants["v43"][0]
        info[label + " machine"] = {"pool_rows_max_abs_diff": same,
                                    "mac_vs_windows_base_mrr": [float(mac_rr.mean()), float(win_rr.mean())],
                                    "molecules_differing": int((delta(mac_rr, win_rr).abs() > 1e-9).sum())}
        info[label] = {"candidates_median": [float(groups_old.median()), float(groups_new.median())],
                       "candidates_p90": [float(groups_old.quantile(0.9)), float(groups_new.quantile(0.9))],
                       "new_rows_share": float(pcl["candidate"].isin(extra_keys).mean())}

    for name in {v for (_s, v) in deltas}:
        if ("A2", name) in deltas and ("A1", name) in deltas:
            a2, a1 = deltas[("A2", name)], deltas[("A1", name)]
            keys = a2.index.union(a1.index)
            mix = MIX_C2 * a2.reindex(keys, fill_value=0.0) + (1 - MIX_C2) * a1.reindex(keys, fill_value=0.0)
            rows.append({"slice": "mix A", "variant": name, **summary(mix), "reference_mrr": np.nan})
            info.setdefault("mix A", {"molecules_only_in_A1": int(len(a1.index.difference(a2.index))),
                                      "note": "a report-A molecule without its truth in the A2 window adds 0.17 dA1 only"})

    base_e = BASE["e180"] / "e180.parquet"
    pcl_e = pcl_dirs["e180"] / "e180.parquet"
    if base_e.exists() and pcl_e.exists():
        base, pcl = pd.read_parquet(base_e), pd.read_parquet(pcl_e)
        old = molecule_rr(base, order_scores(base, bag_scores(base, NOTIMS_BAG), ISDB_U, pop_of(base)))
        pcl_bag_score = bag_scores(pcl, pcl_bag)
        e_variants = {"v43": pop_of(pcl)} | ({"no_pop_new": pop_of(pcl, zero_new=True)} if args.step == 2 else {})
        for name, pop in e_variants.items():
            new = molecule_rr(pcl, order_scores(pcl, pcl_bag_score, ISDB_U, pop))
            rows.append({"slice": "E", "variant": name, **summary(delta(new, old)), "reference_mrr": float(old.mean())})
    if benefit_file.exists():
        frame = pd.read_parquet(benefit_file)
        score = bag_scores(frame, pcl_bag)
        for name, pop in (("v43", pop_of(frame)), ("no_pop_new", pop_of(frame, zero_new=True, zero_truth=True))):
            rr = molecule_rr(frame, order_scores(frame, score, ISDB_U, pop))
            info[f"benefit {name}"] = (
                {"n": int(len(rr)), "dropped": f"n < {MIN_BENEFIT} (sheet)"} if len(rr) < MIN_BENEFIT else
                {"n": int(len(rr)), "mrr": float(rr.mean()), "top1": float((rr >= 1).mean()),
                 "in_top25": float((rr > 0).mean()), "decides": "nothing (informative)"})

    out = pd.DataFrame(rows)
    out_dir = args.extra_dir
    out.to_csv(out_dir / f"step{args.step}.csv", index=False)
    (out_dir / f"step{args.step}_info.json").write_text(json.dumps(info, indent=1))
    print(out.round(4).to_string(index=False))
    print(json.dumps(info, indent=1))
    decides = DECIDES[args.step]
    pick = out[out["variant"] == decides].set_index("slice")
    vetoes = [s for s, bar in VETO[args.step].items() if s in pick.index and pick.loc[s, "mean"] < bar]
    missing = [s for s in VETO[args.step] if s not in pick.index]
    what = {0: "P0 is not sent", 1: "the piece stays out of the package (failure 1 of 2)",
            2: "the piece stays out of the package (failure 2 of 2: the PubChemLite line closes)"}[args.step]
    verdict = (f"VETO: {what} ({', '.join(vetoes)})" if vetoes else
               f"INCOMPLETE (missing {missing})" if missing else "no veto")
    print(f"\nstep {args.step}, {decides} variant: " + "; ".join(
        f"{s} {pick.loc[s, 'mean']:+.4f} [{pick.loc[s, 'ci_low']:+.4f}, {pick.loc[s, 'ci_high']:+.4f}]"
        for s in VETO[args.step] if s in pick.index) + f" -> {verdict}")


if __name__ == "__main__":
    main()
