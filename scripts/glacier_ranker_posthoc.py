"""GLACIER on top of the reference order, local premise (sheet docs/research/2026-10-13-glacier-premise-sheet.md): no
retraining, no GPU. The GLACIER [M+H]+ spectra of the report A / B candidates come from the Kaggle kernel
`kaggle/glacier_simulate` through `build_iceberg_library.py --simulator glacier`
(data/processed/glacier/glacier_library_pos.parquet); the ICEBERG ones are those of 2026-10-05.

For report A (A2 = class 2, A1 = class 1) and report B (B2) the candidates of the ranker tables are ordered by
  reference        z(ranker) + 0.25 * z(ISDB)                      the local form of kernel v35
  gl_w40_<a>       reference + a * z(GLACIER) inside the 40 best candidates of the reference; a = 0.5 decides
  gl_all_0.5       the same over every candidate (shape only)
  ice_w40_0.5      ICEBERG under the same protocol (head to head)
  both_w40_0.5     reference + 0.5 * z(GLACIER) + 0.5 * z(ICEBERG) inside the window
  ice_all_0.5_allq the arm that decided on 2026-10-08 (ICEBERG, every candidate, queries of both polarities): a check,
                   it must reproduce data/processed/iceberg/ranker_posthoc/summary.csv
A fourth cut, E2, is the third local judge (plan 2026-10-12, phase 2.2): the table of
`build_ranker_dataset.py --libagg --evidence --isdb --e180` (500 enveda-180-only structures that neither FPNet nor any
simulator saw), scored here with the reference's own ranker bag, which never trained on them. It is used when that
table is on disk; its simulator arms equal the reference until its candidates are simulated too.
A simulator only sees the molecule's [M+H]+ query spectra (the checkpoints are positive mode; the public notebooks
restrict GLACIER to [M+H]+); a molecule without one keeps the reference order. The arms of a simulator whose library
is not on disk yet are skipped, so the script also runs before the GLACIER kernel has finished.

    python scripts/glacier_ranker_posthoc.py

Writes data/processed/glacier/ranker_posthoc/{summary.csv, groups.parquet, rank_split.csv} for notebook 23.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import channel2, config, data, fpnet_data, ranker, ranker_eval, simlib  # noqa: E402
from build_ranker_dataset import ISDB_LIBRARIES  # noqa: E402
from iceberg_ranker_posthoc import ICEBERG, ICEBERG_DIR, ISDB_U, SLICES, query_draws  # noqa: E402
from isdb_ranker_posthoc import TAU, aligned, delta  # noqa: E402

GLACIER_DIR = config.DATA_PROCESSED_DIR / "glacier"
GLACIER = GLACIER_DIR / "glacier_library_pos.parquet"
E180_LABEL = "E2 (class 2)"
BAG = [ROOT / "models" / "ranker" / f"ranker_gf_ra_c1_0.8_s{i}.txt" for i in range(5)]  # the ranker of kernel v35
ADDUCT = "[M+H]+"
WINDOW = 40
WEIGHTS = (0.25, 0.5, 1.0)
DECIDES = 0.5
DECIDING_ARM = f"gl_w{WINDOW}_{DECIDES}"
CHECK_ARM = f"ice_all_{DECIDES}_allq"
BUCKETS = (("1", 1, 1), ("2", 2, 2), ("3-4", 3, 4), ("5-25", 5, 25), ("26+", 26, 10 ** 9))
# pre-fixed reading (sheet): slice -> threshold on the deciding arm minus the reference
PASS_B2_UNSEEN, NO_HARM_A1 = 0.020, -0.005


def add_similarities(frame: pd.DataFrame, queries: dict, isdb, glacier, iceberg_pos, iceberg, label: str) -> pd.DataFrame:
    """Per candidate row: `gl_sim` / `ice_sim` against the molecule's [M+H]+ queries, `ice_all_sim` against all of
    them (the 2026-10-08 form) and `has_mh`; raises unless the rebuilt queries reproduce the stored `isdb_sim`."""
    n = len(frame)
    gl, ice, ice_all, has_mh, worst = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, bool), 0.0
    keys, stored = frame["candidate"].to_numpy(), frame["isdb_sim"].to_numpy(np.float64)
    molecule, draw, n_spectra = frame["molecule"].to_numpy(), frame["draw"].to_numpy(), frame["n_spectra"].to_numpy()
    start = 0
    for size in ranker.group_sizes(frame["group"].to_numpy()):
        part = slice(start, start + size)
        g = queries[(molecule[start], int(draw[start]))]
        if len(g) != int(n_spectra[start]):
            raise ValueError(f"{label}: {molecule[start]} draw {draw[start]}: {len(g)} rebuilt query spectra, "
                             f"{int(n_spectra[start])} in the table")
        again = isdb.max_similarities(keys[part], isdb.queries(g))
        if not np.array_equal(np.isnan(again), np.isnan(stored[part])):
            raise ValueError(f"{label}: {molecule[start]} draw {draw[start]}: ISDB coverage differs from the table")
        covered = ~np.isnan(again)
        if covered.any():
            worst = max(worst, float(np.abs(again[covered] - stored[part][covered]).max()))
        mh = simlib.query_spectra(g[(g["adduct"] == ADDUCT).to_numpy()], 1.0)
        has_mh[part] = bool(mh)
        if glacier is not None:
            gl[part] = glacier.max_similarities(keys[part], mh)
        ice[part] = iceberg_pos.max_similarities(keys[part], mh)
        ice_all[part] = iceberg.max_similarities(keys[part], iceberg.queries(g))
        start += size
    if worst > 1e-5:
        raise ValueError(f"{label}: rebuilt queries do not reproduce isdb_sim (max difference {worst:.2g})")
    return frame.assign(gl_sim=gl, ice_sim=ice, ice_all_sim=ice_all, has_mh=has_mh)


def arm_scores(frame: pd.DataFrame, with_glacier: bool) -> dict:
    """{arm: score per row}; every term standardized within its group (or its window), uncovered candidates at 0."""
    score, mass_error = frame["score"].to_numpy(np.float64), frame["mass_error_da"].to_numpy(np.float64)
    isdb = frame["isdb_sim"].to_numpy(np.float64)
    gl, ice, ice_all = (frame[c].to_numpy(np.float64) for c in ("gl_sim", "ice_sim", "ice_all_sim"))
    names = ["reference", f"ice_w{WINDOW}_{DECIDES}", CHECK_ARM]
    if with_glacier:
        names += [*(f"gl_w{WINDOW}_{a}" for a in WEIGHTS), f"gl_all_{DECIDES}", f"both_w{WINDOW}_{DECIDES}"]
    out = {name: np.empty(len(frame)) for name in names}
    start = 0
    for size in ranker.group_sizes(frame["group"].to_numpy()):
        part = slice(start, start + size)
        reference = channel2.standardize(score[part]) + ISDB_U * simlib.zscore(isdb[part])
        order = ranker.order_candidates_free(reference, mass_error[part])
        out["reference"][part] = reference
        out[f"ice_w{WINDOW}_{DECIDES}"][part] = simlib.window_rerank(reference, order, [(DECIDES, ice[part])], WINDOW)
        out[CHECK_ARM][part] = simlib.window_rerank(reference, order, [(DECIDES, ice_all[part])])
        if with_glacier:
            for a in WEIGHTS:
                out[f"gl_w{WINDOW}_{a}"][part] = simlib.window_rerank(reference, order, [(a, gl[part])], WINDOW)
            out[f"gl_all_{DECIDES}"][part] = simlib.window_rerank(reference, order, [(DECIDES, gl[part])])
            out[f"both_w{WINDOW}_{DECIDES}"][part] = simlib.window_rerank(
                reference, order, [(DECIDES, gl[part]), (DECIDES, ice[part])], WINDOW)
        start += size
    return out


def truth_rank(frame: pd.DataFrame, scores) -> pd.Series:
    """1-based position of the correct candidate per group under the gate-free order (0 = not among the candidates)."""
    scores = np.asarray(scores, dtype=np.float64)
    mass_error, label, ids = frame["mass_error_da"].to_numpy(np.float64), frame["label"].to_numpy(), frame["group"].to_numpy()
    out, start = {}, 0
    for size in ranker.group_sizes(ids):
        part = slice(start, start + size)
        hit = np.flatnonzero(label[part][ranker.order_candidates_free(scores[part], mass_error[part])] == 1)
        out[ids[start]] = int(hit[0]) + 1 if len(hit) else 0
        start += size
    return pd.Series(out, dtype=np.int64)


def rank_split(groups: pd.DataFrame, column: str, cohort_size: int, label: str, arm: str) -> list:
    """Where the correct candidate sits, over every molecule of the cohort (a molecule is the mean of its draws; one
    without candidates' table rows counts as 'not among the candidates'): share of molecules and MRR@25 they add."""
    rank = groups[column].to_numpy()
    rows = []
    for name, low, high in BUCKETS:
        inside = (rank >= low) & (rank <= high)
        share = pd.Series(inside.astype(float)).groupby(groups["molecule"].to_numpy()).mean()
        rr = pd.Series(np.where(inside & (rank <= config.TOPN), 1.0 / np.maximum(rank, 1), 0.0)).groupby(
            groups["molecule"].to_numpy()).mean()
        rows.append({"slice": label, "arm": arm, "bucket": name, "molecules": share.sum() / cohort_size,
                     "mrr": rr.sum() / cohort_size, "cohort": cohort_size})
    absent = (rank == 0).astype(float)
    missing = cohort_size - groups["molecule"].nunique() + pd.Series(absent).groupby(groups["molecule"].to_numpy()).mean().sum()
    rows.append({"slice": label, "arm": arm, "bucket": "not among the candidates", "molecules": missing / cohort_size,
                 "mrr": 0.0, "cohort": cohort_size})
    return rows


def standard_frame(args, cohorts, present, label, cohort, source, saved_file, regime) -> tuple:
    """(candidate rows with the saved out-of-fold ranker score, the cohort's molecules) of a report A / B cut."""
    saved = pd.read_parquet(args.oof / saved_file)
    frame = aligned(saved[saved["regime"] == regime], pd.read_parquet(getattr(args, source) / f"{cohort}.parquet"), label)
    return frame, [k for k in cohorts[cohort] if k in present]


def e180_frame(directory: Path) -> tuple:
    """(candidate rows scored by the reference's ranker bag, the cohort's molecules) of the third judge."""
    frame = pd.read_parquet(directory / "e180.parquet")
    frame["score"] = ranker.predict(ranker.load_bag(BAG), frame)
    return frame, sorted(pd.read_parquet(directory / "groups.parquet")["molecule"].unique())


def reading(summary: pd.DataFrame) -> str:
    """The pre-fixed rule of the sheet applied to summary.csv."""
    pick = summary[(summary["arm"] == DECIDING_ARM) & (summary["minus"] == "reference")].set_index("slice")
    b2, a1 = pick.loc["B2 (class 2), not seen by the simulator"], pick.loc["A1 (class 1)"]
    unseen = [pick.loc[f"{s}, not seen by the simulator"] for s in ("A1 (class 1)", "A2 (class 2)")]
    harm = b2["mean"] <= 0 or a1["mean"] < NO_HARM_A1 or any(u["ci_high"] < 0 for u in unseen)
    verdict = "FAILS (failure 1 of 2)" if harm else "PASSES" if b2["mean"] >= PASS_B2_UNSEEN else "GREY ZONE (not built alone)"
    return (f"a = {DECIDES}, window {WINDOW} (decides), GLACIER - reference: B2 not seen {b2['mean']:+.4f} "
            f"[{b2['ci_low']:+.4f}, {b2['ci_high']:+.4f}] (pass >= {PASS_B2_UNSEEN:+.3f}, harm <= 0); A1 {a1['mean']:+.4f} "
            f"(harm < {NO_HARM_A1:+.3f}); A1 / A2 not seen {unseen[0]['mean']:+.4f} / {unseen[1]['mean']:+.4f} "
            f"(harm if the whole interval is below 0) -> {verdict}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi")
    parser.add_argument("--data-c1", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi_c1")
    parser.add_argument("--oof", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi" / "results_with_ra_ctrl_rb")
    parser.add_argument("--data-e180", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi_e180")
    parser.add_argument("--glacier", type=Path, default=GLACIER)
    parser.add_argument("--out", type=Path, default=GLACIER_DIR / "ranker_posthoc")
    args = parser.parse_args(argv)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)  # noqa: E731
    args.out.mkdir(parents=True, exist_ok=True)

    isdb, iceberg, iceberg_pos = simlib.load(ISDB_LIBRARIES), simlib.load(ICEBERG), simlib.load(ICEBERG[0])
    glacier = simlib.load(args.glacier) if args.glacier.exists() else None
    if glacier is None:
        log(f"{args.glacier} is not there yet: GLACIER arms skipped")
    folds = pd.read_csv(ICEBERG_DIR / "massspecgym_folds.csv")
    seen_keys = set(folds.loc[folds["fold"] == "train", "k"])  # both checkpoints trained on a real spectrum of these
    cohorts = fpnet_data.load_cohorts()
    meta = data.load_metadata(config.TRAIN_PARQUET)
    present = set(meta["inchikey14"])
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
    log(f"ISDB {len(isdb):,} structures, ICEBERG {len(iceberg):,}, GLACIER {0 if glacier is None else len(glacier):,}")

    jobs = [(label, cohort, class1, lambda a=(label, cohort, source, saved_file, regime): standard_frame(
        args, cohorts, present, *a)) for label, cohort, class1, source, saved_file, regime in SLICES]
    if (args.data_e180 / "e180.parquet").exists():
        jobs.append((E180_LABEL, "e180", False, lambda: e180_frame(args.data_e180)))
    else:
        log(f"{args.data_e180} is not there: cut {E180_LABEL} skipped")
    rows, per_group, split = [], [], []
    for label, cohort, class1, load_frame in jobs:
        frame, keys = load_frame()
        frame = add_similarities(frame, query_draws(meta, keys, cohort, class1, counts), isdb, glacier, iceberg_pos,
                                 iceberg, label)
        by_group = frame.groupby("group")
        truth = frame[frame["label"] == 1].groupby("group")[["isdb_sim", "gl_sim", "ice_sim"]].first().notna()
        groups = pd.DataFrame({"molecule": by_group["molecule"].first()})
        groups["slice"] = label
        groups["seen"] = groups["molecule"].isin(seen_keys).to_numpy()
        groups["has_mh"] = by_group["has_mh"].first()
        groups["n_candidates"] = by_group.size()
        groups["lib_max"] = by_group["lib"].max()
        for column in ("isdb_sim", "gl_sim", "ice_sim"):
            groups[f"truth_{column[:-4]}"] = truth[column].reindex(groups.index, fill_value=False).to_numpy(bool)
            groups[f"candidates_{column[:-4]}"] = frame[column].notna().groupby(frame["group"]).mean()
        groups["formula"] = ranker_eval.group_rr(frame, frame["formula_score"].to_numpy(np.float64), TAU)
        groups["ranker"] = ranker_eval.group_rr(frame, frame["score"].to_numpy(np.float64), TAU, free=True)
        arms = arm_scores(frame, glacier is not None)
        for name, scores in arms.items():
            groups[name] = ranker_eval.group_rr(frame, scores, TAU, free=True)
        groups["rank_reference"] = truth_rank(frame, arms["reference"])
        if glacier is not None:
            groups["rank_glacier"] = truth_rank(frame, arms[DECIDING_ARM])
        groups = groups.reset_index(names="group")
        per_group.append(groups)

        split += rank_split(groups, "rank_reference", len(keys), label, "reference")
        if glacier is not None:
            split += rank_split(groups, "rank_glacier", len(keys), label, DECIDING_ARM)
        subsets = {label: np.ones(len(groups), dtype=bool),
                   f"{label}, seen by the simulator": groups["seen"].to_numpy(),
                   f"{label}, not seen by the simulator": ~groups["seen"].to_numpy(),
                   f"{label}, truth has an ISDB spectrum": groups["truth_isdb"].to_numpy(),
                   f"{label}, truth without ISDB spectrum": ~groups["truth_isdb"].to_numpy()}
        rows.append(delta(groups, "ranker", "formula", label))  # the cut's own check: +0.088 A2, -0.002 A1, +0.061 B2
        for name, mask in subsets.items():
            if not mask.any():
                continue
            rows.append(delta(groups[mask], "reference", "ranker", name))
            rows += [delta(groups[mask], arm, "reference", name) for arm in arms if arm != "reference"]
        log(f"{label}: {len(groups):,} groups, {groups['molecule'].nunique()} of {len(keys)} molecules "
            f"({groups.loc[~groups['seen'], 'molecule'].nunique()} not seen); with an {ADDUCT} query "
            f"{groups['has_mh'].mean():.1%}; truth inside the window of {WINDOW}: "
            f"{((groups['rank_reference'] > 0) & (groups['rank_reference'] <= WINDOW)).mean():.1%}; candidates with a "
            f"spectrum: ISDB {groups['candidates_isdb'].mean():.1%}, ICEBERG {groups['candidates_ice'].mean():.1%}, "
            f"GLACIER {groups['candidates_gl'].mean():.1%}")

    summary = pd.DataFrame(rows)
    old_file = ICEBERG_DIR / "ranker_posthoc" / "summary.csv"
    if old_file.exists():  # the 2026-10-08 deciding arm must come out identical
        old = pd.read_csv(old_file)
        old = old[(old["arm"] == f"ice_{DECIDES}") & (old["minus"] == "reference")]
        old = old.assign(slice=old["slice"].str.replace("by ICEBERG", "by the simulator")).set_index("slice")["mean"]
        new = summary[summary["arm"] == CHECK_ARM].set_index("slice")["mean"]
        worst = float((new.reindex(old.index) - old).abs().max())
        if not worst < 1e-9:
            raise ValueError(f"{CHECK_ARM} does not reproduce {old_file} (max difference {worst:.2g})")
        log(f"check: {CHECK_ARM} reproduces the 2026-10-08 table ({len(old)} slices, max difference {worst:.1g})")
    summary.to_csv(args.out / "summary.csv", index=False)
    pd.concat(per_group, ignore_index=True).to_parquet(args.out / "groups.parquet", index=False)
    pd.DataFrame(split).to_csv(args.out / "rank_split.csv", index=False)
    print(summary[summary["slice"].isin([j[0] for j in jobs]) | summary["slice"].str.contains("not seen")]
          .round(4).to_string(index=False))
    print(pd.DataFrame(split).round(3).to_string(index=False))
    print("\n" + (reading(summary) if glacier is not None else "GLACIER library missing: no reading yet"))


if __name__ == "__main__":
    main()
