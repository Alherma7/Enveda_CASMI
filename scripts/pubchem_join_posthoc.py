"""PubChem join premise, step 3 (sheet docs/research/2026-10-08-pubchem-join-premise-sheet.md): no GPU, no submission.

For report A (A2 = class 2, A1 = class 1) and report B (B2) every (molecule, draw) is ordered as the reference,
z(ranker) + 0.25 * z(ISDB), under these designs:
  reference        pool candidates only, no PubChem
  slots            today's kernel: the 5 PubChem-only structures FPNet likes best at positions 5, 10, 15, 20, 25
  compete          the 50 PubChem-only structures of `pubchem_join_select.py` as ordinary candidates, always
  compete_<t>      compete when the best library match of the group is < t, `slots` otherwise (t = 0.7 decides)
The ranker scores come from the fold models that never saw the molecule (`train_ranker_gatefree.py --save-folds`);
scoring the pool-only tables with them must reproduce the saved out-of-fold scores.

Cost = the truth is in the pool (as in the tables). Benefit (class 2 only) = the truth is supposed to be outside the
pool and inside PubChem: it has no ISDB spectrum, with `slots` it takes a slot when FPNet ranks it in the top 5 of
the PubChem-only structures, with `compete` it joins the list when in their top 50 (displacing the 50th).

Net effect of a design against `reference`, for a share f of test molecules outside the pool and inside PubChem:
0.17 * (class 1 change) + 0.40 * (class 2 change) + f * (mean RR of a PubChem-only truth). Report B has no class 1:
it borrows report A's.

    python scripts/pubchem_join_posthoc.py

Writes data/processed/pubchem_join/posthoc/{groups.parquet, summary.csv, net.csv} for notebook 19.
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
from src import channel2, class2eval, config, pubchem_channel, ranker, ranker_eval, simlib  # noqa: E402
from isdb_ranker_posthoc import aligned  # noqa: E402

JOIN = config.DATA_PROCESSED_DIR / "pubchem_join"
ISDB_U = 0.25  # kernel v35
SLOTS = (5, 10, 15, 20, 25)
K = 50
THRESHOLDS = (0.5, 0.7, 0.8)
DECIDES = "compete_0.7"
SHARE_C1, SHARE_C2 = 0.17, 0.40
OUTSIDE = (0.05, 0.10, 0.20)
# label, cohort, class 1?, table directory argument, saved rows file, regime of the saved rows
SLICES = (("A2", "report_a", False, "data", "oof_rows_report_a.parquet", "class2_report_a"),
          ("A1", "report_a", True, "data_c1", "oof_rows_report_a.parquet", "class1_report_a"),
          ("B2", "report_b", False, "data", "oof_rows_report_b.parquet", "class2"))
ARMS = ("slots", "compete", *(f"compete_{t}" for t in THRESHOLDS))


def fold_scores(frame: pd.DataFrame, folds: dict, models: dict) -> np.ndarray:
    """Score of each row by the models of its molecule's fold (the ones trained without it)."""
    fold = frame["molecule"].map(folds)
    if fold.isna().any():
        raise ValueError(f"molecules without a fold: {sorted(frame.loc[fold.isna(), 'molecule'].unique())[:5]}")
    fold, out = fold.to_numpy(int), np.empty(len(frame))
    for k in np.unique(fold):
        rows = fold == k
        out[rows] = np.mean([ranker.predict(m, frame[rows]) for m in models[k]], axis=0)
    return out


def ranked_keys(keys, score, isdb, mass_error) -> list:
    """Candidates ordered as the reference kernel: z(ranker) + ISDB_U * z(ISDB), ties by mass error."""
    total = channel2.standardize(np.asarray(score, dtype=np.float64)) + ISDB_U * simlib.zscore(np.asarray(isdb, dtype=np.float64))
    return list(np.asarray(keys)[ranker.order_candidates_free(total, mass_error)])


def group_readings(base: pd.DataFrame, joint: pd.DataFrame, picks: pd.DataFrame, truth_fz: float, truth: str,
                   with_benefit: bool) -> dict:
    """RR of the truth under every design for one (molecule, draw). `base` / `joint`: its rows in the pool-only and
    joined tables (with `score`); `picks`: its selected PubChem-only structures, best first (inchikey14, score).
    `truth_fz` NaN = FPNet gave no logits for this draw: nothing is selected and a PubChem-only truth is never offered."""
    rr = lambda order: class2eval.reciprocal_rank_by_key(order, truth)  # noqa: E731
    cols = lambda part: (part["candidate"].to_numpy(), part["score"].to_numpy(), part["isdb_sim"].to_numpy(),  # noqa: E731
                         part["mass_error_da"].to_numpy())
    in_joint = set(joint["candidate"])
    extras = [k for k in picks["inchikey14"] if k in in_joint]
    base_order = ranked_keys(*cols(base))
    lib_max = float(base["lib"].max())
    out = {"lib_max": lib_max, "n_base": len(base), "n_extra": len(joint) - len(base), "reference": rr(base_order),
           "slots": rr(pubchem_channel.merge_slots(base_order, extras[:len(SLOTS)], SLOTS, config.TOPN)),
           "compete": rr(ranked_keys(*cols(joint)))}
    for t in THRESHOLDS:
        out[f"compete_{t}"] = out["compete"] if lib_max < t else out["slots"]
    if not with_benefit:
        return out
    # the truth as a PubChem-only structure: where FPNet puts it among them decides whether it is offered at all
    # 0-based position among the PubChem-only structures
    position = K if np.isnan(truth_fz) else int((picks["score"].to_numpy() > truth_fz).sum())
    out["truth_pubchem_rank"] = position + 1
    out["ben_slots"] = 0.0
    if position < len(SLOTS):
        offered = [*extras[:position], truth, *extras[position:]][:len(SLOTS)]
        out["ben_slots"] = rr(pubchem_channel.merge_slots([k for k in base_order if k != truth], offered, SLOTS, config.TOPN))
    out["ben_compete"] = 0.0
    if position < K:
        part = joint if len(picks) < K else joint[joint["candidate"] != picks["inchikey14"].iloc[-1]]
        keys, score, isdb, mass_error = cols(part)
        out["ben_compete"] = rr(ranked_keys(keys, score, np.where(keys == truth, np.nan, isdb), mass_error))
    for t in THRESHOLDS:
        out[f"ben_compete_{t}"] = out["ben_compete"] if lib_max < t else out["ben_slots"]
    return out


def mean_ci(values: pd.Series) -> dict:
    return ranker_eval.paired_delta(values, pd.Series(0.0, index=values.index))


def net_table(by_molecule: dict, n_boot: int = 10_000) -> pd.DataFrame:
    """Net effect against `reference` per cohort, design and outside share f; the last columns compare each design
    with `slots` (difference and molecule-bootstrap interval; class-1 and class-2 molecules resampled separately)."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    rows = []
    for cohort, c2 in (("report A", "A2"), ("report B", "B2")):
        m1, m2 = by_molecule["A1"], by_molecule[c2]
        i1 = rng.integers(0, len(m1), (n_boot, len(m1)))
        i2 = rng.integers(0, len(m2), (n_boot, len(m2)))
        for f in OUTSIDE:
            def net(arm, pick1=slice(None), pick2=slice(None)):
                d1 = (m1[arm] - m1["reference"]).to_numpy()[pick1].mean(axis=-1)
                d2 = (m2[arm] - m2["reference"]).to_numpy()[pick2].mean(axis=-1)
                return SHARE_C1 * d1 + SHARE_C2 * d2 + f * m2[f"ben_{arm}"].to_numpy()[pick2].mean(axis=-1)
            for arm in ARMS:
                boot = net(arm, i1, i2) - net("slots", i1, i2)
                rows.append({"cohort": cohort, "f": f, "arm": arm, "net": float(net(arm)),
                             "class1_part": SHARE_C1 * float((m1[arm] - m1["reference"]).mean()),
                             "class2_part": SHARE_C2 * float((m2[arm] - m2["reference"]).mean()),
                             "outside_part": f * float(m2[f"ben_{arm}"].mean()),
                             "minus_slots": float(net(arm) - net("slots")),
                             "ci_low": float(np.quantile(boot, 0.025)), "ci_high": float(np.quantile(boot, 0.975))})
    return pd.DataFrame(rows)


def break_even(by_molecule: dict, c2: str, arm: str) -> float:
    """Outside share f from which `arm` beats `slots` (NaN when it never does, 0 when it always does)."""
    m1, m2 = by_molecule["A1"], by_molecule[c2]
    cost = (SHARE_C1 * float((m1["slots"] - m1[arm]).mean()) + SHARE_C2 * float((m2["slots"] - m2[arm]).mean()))
    gain = float((m2[f"ben_{arm}"] - m2["ben_slots"]).mean())
    if gain <= 0:
        return 0.0 if cost < 0 else float("nan")
    return max(0.0, cost / gain)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi")
    parser.add_argument("--data-c1", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi_c1")
    parser.add_argument("--join", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi_pj")
    parser.add_argument("--join-c1", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi_c1_pj")
    parser.add_argument("--oof", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi" / "results_with_ra_ctrl_folds",
                        help="results of train_ranker_gatefree.py --with-report-a --isdb-control --save-folds")
    parser.add_argument("--selection", type=Path, default=JOIN)
    parser.add_argument("--out", type=Path, default=JOIN / "posthoc")
    args = parser.parse_args(argv)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)  # noqa: E731
    args.out.mkdir(parents=True, exist_ok=True)

    folds = json.loads((args.oof / "folds.json").read_text())
    models = {}
    for path in sorted((args.oof / "fold_models").glob("fold*_s*.txt")):
        models.setdefault(int(path.stem.split("_")[0][4:]), []).append(ranker.load(path))
    selection = pd.read_parquet(args.selection / "selection.parquet").sort_values(["molecule", "draw", "rank"])
    picks_of = {key: part[["inchikey14", "score"]] for key, part in selection.groupby(["molecule", "draw"])}
    no_picks = selection.iloc[:0][["inchikey14", "score"]]
    truth_fz = pd.read_parquet(args.selection / "groups.parquet").set_index(["molecule", "draw"])["truth_fz"].to_dict()
    log(f"fold models {{fold: seeds}} {{{', '.join(f'{k}: {len(v)}' for k, v in sorted(models.items()))}}}; "
        f"{len(picks_of):,} groups with PubChem-only structures")

    per_group = []
    for label, cohort, class1, source, saved_file, regime in SLICES:
        saved = pd.read_parquet(args.oof / saved_file)
        base = aligned(saved[saved["regime"] == regime], pd.read_parquet(getattr(args, source) / f"{cohort}.parquet"), label)
        again = fold_scores(base, folds, models)
        worst = float(np.abs(again - base["score"].to_numpy()).max())
        if worst > 1e-6:
            raise ValueError(f"{label}: the fold models do not reproduce the saved out-of-fold scores (max difference {worst:.2g})")
        joint = pd.read_parquet((args.join_c1 if class1 else args.join) / f"{cohort}.parquet")
        joint["score"] = fold_scores(joint, folds, models)
        joint_of = {key: part for key, part in joint.groupby(["molecule", "draw"], sort=False)}
        rows = []
        for (molecule, draw), part in base.groupby(["molecule", "draw"], sort=False):
            joined = joint_of.get((molecule, draw))
            if joined is None:
                raise ValueError(f"{label}: {molecule} draw {draw} is missing from the joined table")
            if not set(part["candidate"]) <= set(joined["candidate"]):
                raise ValueError(f"{label}: {molecule} draw {draw}: pool candidates missing from the joined table")
            rows.append({"slice": label, "molecule": molecule, "draw": int(draw),
                         **group_readings(part, joined, picks_of.get((molecule, draw), no_picks),
                                          truth_fz.get((molecule, draw), np.nan), molecule, with_benefit=not class1)})
        groups = pd.DataFrame(rows)
        per_group.append(groups)
        log(f"{label}: {len(groups):,} groups, {groups['molecule'].nunique()} molecules; saved scores reproduced "
            f"(max difference {worst:.1g}); PubChem-only structures per group: median {groups['n_extra'].median():.0f}, "
            f"groups without any {int((groups['n_extra'] == 0).sum())}")

    groups = pd.concat(per_group, ignore_index=True)
    groups.to_parquet(args.out / "groups.parquet", index=False)
    by_molecule = {label: part.drop(columns=["slice", "draw"]).groupby("molecule").mean() for label, part in groups.groupby("slice")}

    rows = []
    for label, m in by_molecule.items():
        subsets = {label: np.ones(len(m), dtype=bool)}
        for t in THRESHOLDS:
            subsets[f"{label}, best library match < {t}"] = (m["lib_max"] < t).to_numpy()
        for name, mask in subsets.items():
            if not mask.any():
                continue
            for arm in ARMS:
                rows.append({"slice": name, "reading": "truth in the pool", "arm": arm, "minus": "reference",
                             **ranker_eval.paired_delta(m.loc[mask, arm], m.loc[mask, "reference"]),
                             "base_mrr": float(m.loc[mask, "reference"].mean())})
                if m[f"ben_{arm}"].notna().any():
                    rows.append({"slice": name, "reading": "truth only in PubChem", "arm": arm, "minus": "0",
                                 **mean_ci(m.loc[mask, f"ben_{arm}"]), "base_mrr": 0.0})
    summary = pd.DataFrame(rows)
    summary.to_csv(args.out / "summary.csv", index=False)
    net = net_table(by_molecule)
    net["break_even_f"] = [break_even(by_molecule, "A2" if c == "report A" else "B2", arm) for c, arm in zip(net["cohort"], net["arm"])]
    net.to_csv(args.out / "net.csv", index=False)
    print(summary.round(4).to_string(index=False))
    print(net.round(4).to_string(index=False))

    pick = net[(net["arm"] == DECIDES) & (net["f"] == 0.10)].set_index("cohort")
    a1 = float((by_molecule["A1"][DECIDES] - by_molecule["A1"]["reference"]).mean())
    rule1 = bool((pick["minus_slots"] > 0).all())
    print(f"\n{DECIDES}, f = 10 %: net minus slots, report A {pick.loc['report A', 'minus_slots']:+.4f} "
          f"[{pick.loc['report A', 'ci_low']:+.4f}, {pick.loc['report A', 'ci_high']:+.4f}], report B "
          f"{pick.loc['report B', 'minus_slots']:+.4f} [{pick.loc['report B', 'ci_low']:+.4f}, {pick.loc['report B', 'ci_high']:+.4f}] "
          f"(> 0 in both: {rule1}); A1 against the reference without PubChem {a1:+.4f} (>= -0.005: {a1 >= -0.005}) "
          f"-> premise {'PASSES' if rule1 and a1 >= -0.005 else 'FAILS'}")


if __name__ == "__main__":
    main()
