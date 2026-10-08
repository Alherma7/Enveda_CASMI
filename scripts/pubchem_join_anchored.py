"""PubChem join, diagnosis after the failed premise (sheet docs/research/2026-10-08-pubchem-join-premise-sheet.md,
section "Diagnóstico posterior"): no GPU, no submission. EXPLORATORY: written after seeing the premise result.

Why did competing cost so much? The joined tables recompute every group-relative feature (fp_rank, fp_z, gaps,
n_candidates...) with the 50 PubChem-only structures in the list, so the pool candidates' own scores move. Two ways
of scoring are compared, over a grid of k (how many PubChem-only structures compete, the k FPNet likes best) and
d (a fixed discount, in z units of the final order, taken from every PubChem-only structure):
  joint      every row scored with the features of the joined list (what the premise measured at k = 50, d = 0;
             for k < 50 the features still come from the 50-structure list, so this mode is only exact at k = 50)
  anchored   pool candidates keep the score of the pool-only list (today's kernel); only the PubChem-only
             structures take their score from the joined list
Order = z(ranker) + 0.25 * z(ISDB) over the candidates included, minus d for PubChem-only structures. Cost, simulated
benefit (the truth scored as a PubChem-only structure, without ISDB, offered when FPNet ranks it in their top k) and
net effect are the ones of `pubchem_join_posthoc.py`; ties count for the truth (7 report B groups differ from it).

    python scripts/pubchem_join_anchored.py

Writes data/processed/pubchem_join/anchored/{groups.parquet, anatomy.csv, grid.csv} for notebook 20.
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
import pubchem_join_posthoc as posthoc  # noqa: E402
from isdb_ranker_posthoc import aligned  # noqa: E402
from src import channel2, config, ranker, simlib  # noqa: E402

KS = (1, 2, 3, 5, 10, 20, 50)
DISCOUNTS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
MODES = ("joint", "anchored")
CONDITIONS = (None, 0.7)  # compete always / only when the best library match is below it (slots otherwise)


def total(score, isdb) -> np.ndarray:
    return channel2.standardize(np.asarray(score, dtype=np.float64)) + posthoc.ISDB_U * simlib.zscore(np.asarray(isdb, dtype=np.float64))


def rr(n_above: int) -> float:
    return 1.0 / (n_above + 1) if n_above < config.TOPN else 0.0


def group_grid(base: pd.DataFrame, joint: pd.DataFrame, picks, truth_fz: float, truth: str, with_benefit: bool) -> tuple:
    """(grid readings, anatomy) of one (molecule, draw). `picks`: its PubChem-only structures, best first, or None."""
    order = {} if picks is None else {key: i for i, key in enumerate(picks["inchikey14"])}
    cand = joint["candidate"].to_numpy()
    place = np.array([order.get(c, -1) for c in cand])  # FPNet position among the PubChem-only structures, -1 = pool
    is_truth = cand == truth
    isdb = joint["isdb_sim"].to_numpy()
    base_score = dict(zip(base["candidate"], base["score"]))
    scores = {"joint": joint["score"].to_numpy()}
    scores["anchored"] = np.array([base_score[c] if p < 0 else s for c, p, s in zip(cand, place, scores["joint"])])
    position = (10 ** 6 if picks is None or np.isnan(truth_fz) else int((picks["score"].to_numpy() > truth_fz).sum()))

    base_total = total(base["score"], base["isdb_sim"])
    base_truth = base_total[base["candidate"].to_numpy() == truth][0]
    out = {"lib_max": float(base["lib"].max()), "reference": rr(int((base_total > base_truth).sum()))}
    for mode in MODES:
        score = scores[mode]
        for k in KS:
            keep = (place < k)  # pool (-1) and the k best PubChem-only structures
            t, extra = total(score[keep], isdb[keep]), place[keep] >= 0
            t_truth = t[is_truth[keep]][0]
            if with_benefit:
                keep_b = place < k - 1  # the truth takes one of the k places
                truth_b = is_truth[keep_b]
                tb = total(np.where(truth_b, scores["joint"][keep_b], score[keep_b]), np.where(truth_b, np.nan, isdb[keep_b]))
                extra_b, tb_truth = place[keep_b] >= 0, tb[truth_b][0]
            for d in DISCOUNTS:
                out[f"cost|{mode}|{k}|{d}"] = rr(int((~extra & (t > t_truth)).sum() + (extra & (t - d > t_truth)).sum()))
                if with_benefit:
                    above = (~extra_b & ~truth_b & (tb > tb_truth - d)).sum() + (extra_b & (tb > tb_truth)).sum()
                    out[f"ben|{mode}|{k}|{d}"] = rr(int(above)) if position < k else 0.0

    t = total(scores["joint"], isdb)
    ta = total(scores["anchored"], isdb)
    is_extra = place >= 0
    anatomy = {"pool_above_reference": int((base_total > base_truth).sum()),
               "pool_above_joint": int((~is_extra & (t > t[is_truth][0])).sum()),
               "extras_above_joint": int((is_extra & (t > t[is_truth][0])).sum()),
               "extras_above_anchored": int((is_extra & (ta > ta[is_truth][0])).sum()),
               "truth_score_pool_list": float(base_score[truth]), "truth_score_joined_list": float(scores["joint"][is_truth][0]),
               "truth_fp_rank_pool_list": float(base.loc[base["candidate"] == truth, "fp_rank"].iloc[0]),
               "truth_fp_rank_joined_list": float(joint.loc[is_truth, "fp_rank"].iloc[0]),
               "best_extra_score": float(scores["joint"][is_extra].max()) if is_extra.any() else np.nan}
    return out, anatomy


def grid_table(groups: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """One row per (cohort, mode, condition, k, discount): costs, benefit, net minus slots at each outside share (with
    a molecule-bootstrap interval) and the break-even share."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    rows = []
    for condition in CONDITIONS:
        frame = groups.copy()
        if condition is not None:  # above the threshold the design is today's slots
            high = (frame["lib_max"] >= condition).to_numpy()
            for col in frame.columns:
                if col.startswith("cost|"):
                    frame.loc[high, col] = frame.loc[high, "slots"]
                elif col.startswith("ben|"):
                    frame.loc[high, col] = frame.loc[high, "ben_slots"]
        by = {label: part.drop(columns=["slice", "draw"]).groupby("molecule").mean() for label, part in frame.groupby("slice")}
        for cohort, c2 in (("report A", "A2"), ("report B", "B2")):
            m1, m2 = by["A1"], by[c2]
            i1 = rng.integers(0, len(m1), (n_boot, len(m1)))
            i2 = rng.integers(0, len(m2), (n_boot, len(m2)))
            ref1, ref2 = m1["reference"].to_numpy(), m2["reference"].to_numpy()
            slots1, slots2, ben_slots = m1["slots"].to_numpy(), m2["slots"].to_numpy(), m2["ben_slots"].to_numpy()
            for mode in MODES:
                for k in KS:
                    for d in DISCOUNTS:
                        c1, c2v = m1[f"cost|{mode}|{k}|{d}"].to_numpy(), m2[f"cost|{mode}|{k}|{d}"].to_numpy()
                        ben = m2[f"ben|{mode}|{k}|{d}"].to_numpy()
                        cost = posthoc.SHARE_C1 * (slots1 - c1).mean() + posthoc.SHARE_C2 * (slots2 - c2v).mean()
                        gain = (ben - ben_slots).mean()
                        row = {"cohort": cohort, "mode": mode, "condition": "always" if condition is None else f"lib < {condition}",
                               "k": k, "discount": d, "class1_vs_reference": (c1 - ref1).mean(), "class2_vs_reference": (c2v - ref2).mean(),
                               "benefit": ben.mean(), "benefit_slots": ben_slots.mean(),
                               "break_even_f": (0.0 if cost <= 0 else np.nan) if gain <= 0 else max(0.0, cost / gain)}
                        for f in posthoc.OUTSIDE:
                            diff = lambda p1, p2: (posthoc.SHARE_C1 * (c1 - slots1)[p1].mean(axis=-1)  # noqa: E731
                                                   + posthoc.SHARE_C2 * (c2v - slots2)[p2].mean(axis=-1) + f * (ben - ben_slots)[p2].mean(axis=-1))
                            boot = diff(i1, i2)
                            row[f"net_minus_slots_f{int(f * 100)}"] = float(diff(slice(None), slice(None)))
                            row[f"ci_low_f{int(f * 100)}"] = float(np.quantile(boot, 0.025))
                            row[f"ci_high_f{int(f * 100)}"] = float(np.quantile(boot, 0.975))
                        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi")
    parser.add_argument("--data-c1", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi_c1")
    parser.add_argument("--join", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi_pj")
    parser.add_argument("--join-c1", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi_c1_pj")
    parser.add_argument("--oof", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi" / "results_with_ra_ctrl_folds")
    parser.add_argument("--selection", type=Path, default=posthoc.JOIN)
    parser.add_argument("--posthoc", type=Path, default=posthoc.JOIN / "posthoc", help="output of pubchem_join_posthoc.py (the slots readings)")
    parser.add_argument("--out", type=Path, default=posthoc.JOIN / "anchored")
    parser.add_argument("--n-boot", type=int, default=2000)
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
    truth_fz = pd.read_parquet(args.selection / "groups.parquet").set_index(["molecule", "draw"])["truth_fz"].to_dict()

    rows, anatomy = [], []
    for label, cohort, class1, source, saved_file, regime in posthoc.SLICES:
        saved = pd.read_parquet(args.oof / saved_file)
        base = aligned(saved[saved["regime"] == regime], pd.read_parquet(getattr(args, source) / f"{cohort}.parquet"), label)
        joint = pd.read_parquet((args.join_c1 if class1 else args.join) / f"{cohort}.parquet")
        joint["score"] = posthoc.fold_scores(joint, folds, models)
        joint_of = {key: part for key, part in joint.groupby(["molecule", "draw"], sort=False)}
        for (molecule, draw), part in base.groupby(["molecule", "draw"], sort=False):
            readings, anat = group_grid(part, joint_of[(molecule, draw)], picks_of.get((molecule, draw)),
                                        truth_fz.get((molecule, draw), np.nan), molecule, with_benefit=not class1)
            rows.append({"slice": label, "molecule": molecule, "draw": int(draw), **readings})
            anatomy.append({"slice": label, "molecule": molecule, "draw": int(draw), **anat})
        log(f"{label}: {sum(r['slice'] == label for r in rows):,} groups")

    groups = pd.DataFrame(rows)
    slots = pd.read_parquet(args.posthoc / "groups.parquet")[["slice", "molecule", "draw", "slots", "ben_slots", "compete", "ben_compete"]]
    groups = groups.merge(slots, on=["slice", "molecule", "draw"], validate="one_to_one")
    same = np.isclose(groups["cost|joint|50|0.0"], groups["compete"])
    log(f"joint, k = 50, no discount reproduces `compete` of the premise in {same.mean():.1%} of the groups "
        f"(mean difference {float((groups['cost|joint|50|0.0'] - groups['compete']).mean()):+.4f})")
    groups.drop(columns=["compete", "ben_compete"]).to_parquet(args.out / "groups.parquet", index=False)

    anat = pd.DataFrame(anatomy)
    summary = anat.drop(columns=["molecule", "draw"]).groupby("slice").mean()
    for name, col, least in (("share_groups_extra_above_joint", "extras_above_joint", 1), ("share_groups_extra_above_anchored", "extras_above_anchored", 1)):
        summary[name] = (anat[col] >= least).groupby(anat["slice"]).mean()
    summary.T.to_csv(args.out / "anatomy.csv")
    print(summary.T.round(3).to_string())

    grid = grid_table(groups, args.n_boot)
    grid.to_csv(args.out / "grid.csv", index=False)
    show = grid[(grid["k"] == 50) & grid["discount"].isin([0.0, 0.5, 1.0])]
    print(show[["cohort", "mode", "condition", "discount", "class1_vs_reference", "class2_vs_reference", "benefit", "benefit_slots",
                "net_minus_slots_f10", "ci_low_f10", "ci_high_f10", "break_even_f"]].round(4).to_string(index=False))
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
