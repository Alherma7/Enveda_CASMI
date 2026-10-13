"""Where the reference order loses, read from tables already on disk (no training, no GPU): the out-of-fold ranker
scores of report A (A2 = class 2, A1 = class 1) and report B (B2) plus the fold models that produced them
(`train_ranker_gatefree.py --with-report-a --c1-share 0.8 --isdb-control --save-folds`).

Reference = z(ranker) + 0.25 * z(ISDB), the local form of kernel v35. For every (molecule, draw) group where the
correct structure is a candidate but not first, the candidate the reference puts first ("winner") is compared with it:
  buckets.csv       share of groups and of the lost MRR by rank bucket and by the group's best library match
  signals.csv       per signal, how often the correct structure beats the winner / is the best of all candidates
  margins.csv       how far the winner is ahead, in standard deviations of the group's reference score
  attribution.csv   which feature family carries the winner's lead, from the fold models' own contributions
                    (TreeSHAP of the models that never saw the molecule), mean of winner minus truth
  regimes.csv       out-of-fold MRR of ranker and formula per training regime (context)
and, from the saved runs of the same ranker with other Class-1 shares of the training weight
(data/processed/ranker_gf/results_with_ra*; the reference recipe is 0.8):
  weights.csv       out-of-fold MRR per regime and share
  oracle.csv        what knowing the class would give: Class-2 groups scored by the 0.26 ranker and Class-1 groups by
                    the 0.9 one, minus the 0.8 ranker, paired by molecule
  router.csv        report A only: the same choice made by a rule on the group's best library match

    python scripts/ranker_loss_anatomy.py

Writes data/processed/ranker_gfi/anatomy/.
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
sys.path.insert(0, str(ROOT / "scripts"))
from src import channel2, config, evaluate, ranker, simlib  # noqa: E402
from iceberg_ranker_posthoc import ISDB_U, SLICES  # noqa: E402
from isdb_ranker_posthoc import aligned  # noqa: E402

FAMILIES = {
    "library": ("lib", "max_lib", "lib_mean", "lib_top3", "lib_nspec", "lib_same_adduct", "lib_rank", "lib_gap",
                "lib_x_fz", "agree_lib"),
    "analogs": ("analog_score", "best_analog_tanimoto", "sim_of_best_tanimoto_analog", "analog_gap_to_max",
                "max_analog_sim", "analog_rank", "analog_z", "agree_analog", "tan_zero_shift"),
    "fingerprint net": ("fp_raw", "fp_z", "fp_rank", "fp_gap_to_max", "fp_single", "fp_single_rank", "fp_merged",
                        "fp_merged_rank", "fp_cos"),
    "fragments": ("frag_score", "frag_rank", "frag_gap_to_max", "frag_z", "frag_n_peaks"),
    "hand formula": ("formula_score",),
    "mass and context": ("mass_error_ppm", "n_candidates", "n_spectra", "target_mass"),
}
SIGNALS = {"fingerprint net": "fp_z", "analogs": "analog_z", "library": "lib", "fragments": "frag_z", "ISDB": "isdb_sim",
           "hand formula": "formula_score", "ranker alone": "score"}
BUCKETS = (("2", 2, 2), ("3-5", 3, 5), ("6-25", 6, 25), ("26+", 26, 10 ** 9))
LIB_BINS = (("no library hit", -1.0, 1e-9), ("0 to 0.5", 1e-9, 0.5), ("0.5 to 0.8", 0.5, 0.8), ("0.8 or more", 0.8, 9.0))
SHARE_RUNS = {0.26: "results_with_ra", 0.5: "results_with_ra_c1_0.5", 0.65: "results_with_ra_c1_0.65",
              0.8: "results_with_ra_c1_0.8", 0.9: "results_with_ra_c1_0.9"}
CLASS2_SHARE, CLASS1_SHARE, REFERENCE_SHARE = 0.26, 0.9, 0.8
TAUS = (0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01)


def group_rr_and_lib(frame: pd.DataFrame) -> pd.DataFrame:
    """Per group of saved out-of-fold rows: regime, RR@25 under the gate-free order, best library match."""
    score, label = frame["score"].to_numpy(np.float64), frame["label"].to_numpy()
    mass_error, lib, regime = frame["mass_error_da"].to_numpy(np.float64), frame["max_lib"].to_numpy(), frame["regime"].to_numpy()
    rows, start = [], 0
    for size in ranker.group_sizes(frame["group"].to_numpy()):
        part = slice(start, start + size)
        hit = np.flatnonzero(label[part][ranker.order_candidates_free(score[part], mass_error[part])] == 1)
        rows.append((regime[start], 1.0 / (hit[0] + 1) if len(hit) and hit[0] < config.TOPN else 0.0, lib[start]))
        start += size
    return pd.DataFrame(rows, columns=["regime", "rr", "max_lib"])


def class_weight_tables(base: Path) -> dict:
    """weights / oracle / router tables from the runs with different Class-1 shares (same groups in all of them)."""
    groups = None
    for share, folder in SHARE_RUNS.items():
        g = pd.read_parquet(base / folder / "oof_groups.parquet").rename(
            columns={"rr_ranker": f"share {share}", "rr_formula": f"formula {share}"})
        groups = g if groups is None else groups.merge(g, on=["group", "molecule", "regime"], validate="one_to_one")
    weights = groups.groupby("regime").agg(molecules=("molecule", "nunique"), formula=(f"formula {REFERENCE_SHARE}", "mean"),
                                           **{f"share {s}": (f"share {s}", "mean") for s in SHARE_RUNS}).reset_index()
    class2 = groups["regime"].str.startswith("class2").to_numpy()
    groups["oracle"] = np.where(class2, groups[f"share {CLASS2_SHARE}"], groups[f"share {CLASS1_SHARE}"])
    oracle = []
    for regime, sub in groups.groupby("regime"):
        m = sub.groupby("molecule")[["oracle", f"share {REFERENCE_SHARE}"]].mean()
        diff = (m["oracle"] - m[f"share {REFERENCE_SHARE}"]).to_numpy()
        low, high = evaluate.paired_bootstrap_ci(diff, random_state=config.RANDOM_STATE)
        oracle.append({"regime": regime, "molecules": len(m), "mean": diff.mean(), "ci_low": low, "ci_high": high})
    per = {s: group_rr_and_lib(pd.read_parquet(base / SHARE_RUNS[s] / "oof_rows_report_a.parquet"))
           for s in (CLASS2_SHARE, REFERENCE_SHARE, CLASS1_SHARE)}
    ref, router = per[REFERENCE_SHARE], []
    for tau in TAUS:
        to_class2 = (ref["max_lib"] < tau).to_numpy()
        routed = np.where(to_class2, per[CLASS2_SHARE]["rr"], per[CLASS1_SHARE]["rr"])
        row = {"tau": tau}
        for regime, name in (("class2_report_a", "A2"), ("class1_report_a", "A1")):
            mask = (ref["regime"] == regime).to_numpy()
            row[f"{name} minus reference"] = float((routed[mask] - ref.loc[mask, "rr"]).mean())
            row[f"{name} sent to the class-2 ranker"] = float(to_class2[mask].mean())
        router.append(row)
    quantiles = ref.groupby("regime")["max_lib"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).unstack().reset_index()
    return {"weights": weights, "oracle": pd.DataFrame(oracle), "router": pd.DataFrame(router), "max_lib_quantiles": quantiles}


def contributions(frame: pd.DataFrame, folds: dict, model_dir: Path, seeds=(0, 1)) -> tuple:
    """(TreeSHAP contributions per row and feature, the score they add up to), from the models of each row's fold."""
    fold = frame["molecule"].map(folds).to_numpy()
    names = None
    out, total = None, np.zeros(len(frame))
    for k in sorted(set(fold)):
        rows = np.flatnonzero(fold == k)
        parts = []
        for seed in seeds:
            model = ranker.load(model_dir / f"fold{k}_s{seed}.txt")
            names = names or list(model.feature_name())
            x = frame.iloc[rows][names].to_numpy(dtype=np.float32)
            best = model.best_iteration
            parts.append(model.predict(x, num_iteration=best if best and best > 0 else None, pred_contrib=True))
        mean = np.mean(parts, axis=0)
        if out is None:
            out = np.zeros((len(frame), len(names)))
        out[rows] = mean[:, :-1]
        total[rows] = mean.sum(axis=1)
    return pd.DataFrame(out, columns=names, index=frame.index), total


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi")
    parser.add_argument("--data-c1", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi_c1")
    parser.add_argument("--oof", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi" / "results_with_ra_ctrl_folds")
    parser.add_argument("--out", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi" / "anatomy")
    parser.add_argument("--shares", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gf")
    args = parser.parse_args(argv)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)  # noqa: E731
    args.out.mkdir(parents=True, exist_ok=True)
    folds = json.loads((args.oof / "folds.json").read_text())

    buckets, signals, margins, attribution = [], [], [], []
    for label, cohort, _class1, source, saved_file, regime in SLICES:
        saved = pd.read_parquet(args.oof / saved_file)
        frame = aligned(saved[saved["regime"] == regime], pd.read_parquet(getattr(args, source) / f"{cohort}.parquet"), label)
        contrib, total = contributions(frame, folds, args.oof / "fold_models")
        worst = float(np.abs(total - frame["score"].to_numpy()).max())
        if worst > 1e-6:
            raise ValueError(f"{label}: the fold models do not reproduce the saved out-of-fold score ({worst:.2g})")
        score, isdb = frame["score"].to_numpy(np.float64), frame["isdb_sim"].to_numpy(np.float64)
        mass_error, truth_flag = frame["mass_error_da"].to_numpy(np.float64), frame["label"].to_numpy() == 1
        values = {name: frame[column].to_numpy(np.float64) for name, column in SIGNALS.items()}
        family_sum = {name: contrib[[c for c in columns if c in contrib.columns]].sum(axis=1).to_numpy()
                      for name, columns in FAMILIES.items()}
        records, start = [], 0
        for size in ranker.group_sizes(frame["group"].to_numpy()):
            part = slice(start, start + size)
            reference = channel2.standardize(score[part]) + ISDB_U * simlib.zscore(isdb[part])
            order = ranker.order_candidates_free(reference, mass_error[part])
            hit = np.flatnonzero(truth_flag[part][order])
            rank = int(hit[0]) + 1
            record = {"rank": rank, "max_lib": float(values["library"][part].max()), "n": size}
            if rank > 1:
                truth, winner = start + order[hit[0]], start + order[0]
                sd = reference.std()
                record["margin"] = float((reference[order[0]] - reference[order[hit[0]]]) / sd) if sd > 0 else 0.0
                record["winner_lib"], record["truth_lib"] = values["library"][winner], values["library"][truth]
                for name, column in values.items():
                    t, w = column[truth], column[winner]
                    record[f"beats|{name}"] = bool(t > w) if not (np.isnan(t) or np.isnan(w)) else np.nan
                    covered = column[part][~np.isnan(column[part])]
                    record[f"best|{name}"] = bool(len(covered) and not np.isnan(t) and t >= covered.max())
                for name, summed in family_sum.items():
                    record[f"lead|{name}"] = float(summed[winner] - summed[truth])
            records.append(record)
            start += size
        groups = pd.DataFrame(records)
        groups["rr"] = np.where(groups["rank"] <= config.TOPN, 1.0 / groups["rank"], 0.0)
        groups["loss"] = 1.0 - groups["rr"]
        lost = groups[groups["rank"] > 1]
        log(f"{label}: {len(groups):,} groups with the truth among the candidates, MRR {groups['rr'].mean():.3f}, "
            f"{len(lost):,} lost; fold models reproduce the saved scores (max difference {worst:.1g})")

        for name, low, high in BUCKETS:
            inside = groups[(groups["rank"] >= low) & (groups["rank"] <= high)]
            buckets.append({"slice": label, "cut": "rank of the truth", "bucket": name, "groups": len(inside) / len(groups),
                            "share_of_loss": inside["loss"].sum() / groups["loss"].sum()})
        for name, low, high in LIB_BINS:
            inside = groups[(groups["max_lib"] > low) & (groups["max_lib"] <= high)] if low >= 0 else groups[groups["max_lib"] <= high]
            buckets.append({"slice": label, "cut": "best library match of the group", "bucket": name,
                            "groups": len(inside) / len(groups), "share_of_loss": inside["loss"].sum() / groups["loss"].sum(),
                            "mrr": inside["rr"].mean() if len(inside) else np.nan})
        for name, low, high in BUCKETS[:3]:
            inside = lost[(lost["rank"] >= low) & (lost["rank"] <= high)]
            if not len(inside):
                continue
            row = {"slice": label, "rank": name, "groups": len(inside)}
            for signal in SIGNALS:
                row[f"truth beats winner|{signal}"] = inside[f"beats|{signal}"].astype(float).mean()
                row[f"truth is the best|{signal}"] = inside[f"best|{signal}"].mean()
            own = ["fingerprint net", "analogs", "library", "fragments", "ISDB"]
            row["no own signal prefers the truth"] = (~inside[[f"beats|{s}" for s in own]].fillna(False).astype(bool).any(axis=1)).mean()
            row["truth is the best in some own signal"] = inside[[f"best|{s}" for s in own]].any(axis=1).mean()
            row["winner has a library hit >= 0.5"] = (inside["winner_lib"] >= 0.5).mean()
            signals.append(row)
            margins.append({"slice": label, "rank": name, "groups": len(inside),
                            **{f"q{int(q * 100)}": inside["margin"].quantile(q) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
                            "below_0.25_sd": (inside["margin"] < 0.25).mean(), "below_0.5_sd": (inside["margin"] < 0.5).mean()})
            lead = inside[[f"lead|{f}" for f in FAMILIES]].mean()
            attribution.append({"slice": label, "rank": name, "groups": len(inside), "total_lead": lead.sum(),
                                **{f: lead[f"lead|{f}"] for f in FAMILIES}})

    oof_groups = pd.read_parquet(args.oof / "oof_groups.parquet")
    by_regime = oof_groups.groupby("regime").agg(groups=("group", "size"), molecules=("molecule", "nunique"),
                                                 ranker=("rr_ranker", "mean"), formula=("rr_formula", "mean")).reset_index()
    tables = {"buckets": pd.DataFrame(buckets), "signals": pd.DataFrame(signals), "margins": pd.DataFrame(margins),
              "attribution": pd.DataFrame(attribution), "regimes": by_regime, **class_weight_tables(args.shares)}
    pd.set_option("display.width", 250)
    for name, table in tables.items():
        table.to_csv(args.out / f"{name}.csv", index=False)
        print(f"\n=== {name}")
        print((table.set_index(["slice", "rank"]).T if name == "signals" else table).round(3).to_string())


if __name__ == "__main__":
    main()
