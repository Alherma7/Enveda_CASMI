"""ICEBERG on top of the gate-free ranker, step 0 (sheet docs/research/2026-10-08-iceberg-with-ranker-sheet.md): no
retraining, no GPU. The ICEBERG spectra of the report A / B candidates were simulated on 2026-10-05
(data/processed/iceberg/iceberg_library_{pos,neg}.parquet).

For report A (A2 = class 2, A1 = class 1) and report B (B2) the candidates of the ranker tables are ordered by
  reference   z(ranker) + 0.25 * z(ISDB)                    the local form of kernel v35
  ice_<a>     reference + a * z(ICEBERG), a = 0.25 / 0.5 / 1.0   (a = 0.5 decides, fixed before any result)
  iceonly_0.5 z(ranker) + 0.5 * z(ICEBERG)                  ICEBERG instead of ISDB
  ice_0.5_nolib  ice_0.5, but the reference order in groups whose best library match is >= 0.9
and compared paired by molecule. The ranker scores are the out-of-fold ones of
`train_ranker_gatefree.py --with-report-a --c1-share 0.8 --isdb-control --tag _with_ra_ctrl_rb`. The tables do not keep
the query spectra, so the query draws are rebuilt exactly as `build_ranker_dataset.py` made them; the stored `isdb_sim`
is recomputed from them and must come out identical (the check that the queries are the same).

    python scripts/iceberg_ranker_posthoc.py

Writes data/processed/iceberg/ranker_posthoc/{summary.csv, groups.parquet} for notebook 17.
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
from src import channel2, class2eval, config, data, fpnet_data, ranker, ranker_data, ranker_eval, simlib  # noqa: E402
from build_ranker_dataset import ISDB_LIBRARIES, SPEC_COLS  # noqa: E402
from isdb_ranker_posthoc import TAU, aligned, delta  # noqa: E402

ICEBERG_DIR = config.DATA_PROCESSED_DIR / "iceberg"
ICEBERG = (ICEBERG_DIR / "iceberg_library_pos.parquet", ICEBERG_DIR / "iceberg_library_neg.parquet")
ISDB_U = 0.25  # kernel v35
WEIGHTS = (0.25, 0.5, 1.0)
DECIDES = 0.5
LIB_OFF = 0.9
DRAWS = 5
# label, cohort, class-1 condition, table directory argument, saved rows file, regime of the saved rows
SLICES = (("A2 (class 2)", "report_a", False, "data", "oof_rows_report_a.parquet", "class2_report_a"),
          ("A1 (class 1)", "report_a", True, "data_c1", "oof_rows_report_a.parquet", "class1_report_a"),
          ("B2 (class 2)", "report_b", False, "data", "oof_rows_report_b.parquet", "class2"))


def query_draws(meta: pd.DataFrame, keys: list, cohort: str, class1: bool, counts: np.ndarray) -> dict:
    """{(molecule, draw): its query spectra rows}, the draws of `build_ranker_dataset.py` for that cohort."""
    if class1:
        assignment = ranker_data.class1_assignment(meta, keys, ranker_data.QUERY_LIBS[cohort])
        pairs = {f"{key}|{lib}" for key, lib in assignment.items()}
        query_pool = meta.index[(meta["inchikey14"] + "|" + meta["ingest_lib"]).isin(pairs).to_numpy()]
    else:
        query_pool = meta.index[meta["inchikey14"].isin(set(keys)) & meta["ingest_lib"].isin(ranker_data.QUERY_LIBS[cohort])]
    rows_d = [class2eval.sample_query_rows(meta, query_pool, counts, seed=d) for d in range(DRAWS)]
    qdf = data.load_rows_by_position(config.TRAIN_PARQUET, pd.Index(np.unique(np.concatenate(rows_d))), columns=SPEC_COLS)
    out = {}
    for d, rows in enumerate(rows_d):
        for molecule, g in qdf.loc[rows].groupby("inchikey14", sort=False):
            out[(molecule, d)] = g
    return out


def add_iceberg(frame: pd.DataFrame, queries: dict, isdb, iceberg, label: str) -> pd.DataFrame:
    """`ice_sim` per candidate row; raises unless the rebuilt queries reproduce the stored `isdb_sim`."""
    ice, worst = np.full(len(frame), np.nan), 0.0
    keys, stored = frame["candidate"].to_numpy(), frame["isdb_sim"].to_numpy(np.float64)
    molecule, draw = frame["molecule"].to_numpy(), frame["draw"].to_numpy()
    start = 0
    for size in ranker.group_sizes(frame["group"].to_numpy()):
        part = slice(start, start + size)
        g = queries[(molecule[start], int(draw[start]))]
        again = isdb.max_similarities(keys[part], isdb.queries(g))
        if not np.array_equal(np.isnan(again), np.isnan(stored[part])):
            raise ValueError(f"{label}: {molecule[start]} draw {draw[start]}: ISDB coverage differs from the table")
        covered = ~np.isnan(again)
        if covered.any():
            worst = max(worst, float(np.abs(again[covered] - stored[part][covered]).max()))
        ice[part] = iceberg.max_similarities(keys[part], iceberg.queries(g))
        start += size
    if worst > 1e-5:
        raise ValueError(f"{label}: rebuilt queries do not reproduce isdb_sim (max difference {worst:.2g})")
    return frame.assign(ice_sim=ice)


def arm_scores(frame: pd.DataFrame) -> dict:
    """{arm: score per row}; every term standardized within its group, uncovered candidates at 0."""
    score = frame["score"].to_numpy(np.float64)
    isdb, ice = frame["isdb_sim"].to_numpy(np.float64), frame["ice_sim"].to_numpy(np.float64)
    lib = frame["lib"].to_numpy(np.float64)
    names = ["reference", *(f"ice_{a}" for a in WEIGHTS), f"iceonly_{DECIDES}", f"ice_{DECIDES}_nolib"]
    out = {name: np.empty(len(frame)) for name in names}
    start = 0
    for size in ranker.group_sizes(frame["group"].to_numpy()):
        part = slice(start, start + size)
        z_ranker, z_ice = channel2.standardize(score[part]), simlib.zscore(ice[part])
        reference = z_ranker + ISDB_U * simlib.zscore(isdb[part])
        out["reference"][part] = reference
        for a in WEIGHTS:
            out[f"ice_{a}"][part] = reference + a * z_ice
        out[f"iceonly_{DECIDES}"][part] = z_ranker + DECIDES * z_ice
        out[f"ice_{DECIDES}_nolib"][part] = reference if lib[part].max() >= LIB_OFF else reference + DECIDES * z_ice
        start += size
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi")
    parser.add_argument("--data-c1", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi_c1")
    parser.add_argument("--oof", type=Path, default=config.DATA_PROCESSED_DIR / "ranker_gfi" / "results_with_ra_ctrl_rb")
    parser.add_argument("--out", type=Path, default=ICEBERG_DIR / "ranker_posthoc")
    args = parser.parse_args(argv)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)  # noqa: E731
    args.out.mkdir(parents=True, exist_ok=True)

    isdb, iceberg = simlib.load(ISDB_LIBRARIES), simlib.load(ICEBERG)
    folds = pd.read_csv(ICEBERG_DIR / "massspecgym_folds.csv")
    seen_keys = set(folds.loc[folds["fold"] == "train", "k"])  # ICEBERG trained on a real spectrum of these
    cohorts = fpnet_data.load_cohorts()
    meta = data.load_metadata(config.TRAIN_PARQUET)
    present = set(meta["inchikey14"])
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
    log(f"ISDB {len(isdb):,} structures, ICEBERG {len(iceberg):,}")

    rows, per_group = [], []
    for label, cohort, class1, source, saved_file, regime in SLICES:
        saved = pd.read_parquet(args.oof / saved_file)
        frame = aligned(saved[saved["regime"] == regime], pd.read_parquet(getattr(args, source) / f"{cohort}.parquet"), label)
        queries = query_draws(meta, [k for k in cohorts[cohort] if k in present], cohort, class1, counts)
        frame = add_iceberg(frame, queries, isdb, iceberg, label)
        truth = frame[frame["label"] == 1].groupby("group")[["isdb_sim", "ice_sim"]].first().notna()
        groups = pd.DataFrame({"molecule": frame.groupby("group")["molecule"].first()})
        groups["slice"] = label
        groups["seen"] = groups["molecule"].isin(seen_keys).to_numpy()
        groups["truth_isdb"] = truth["isdb_sim"].reindex(groups.index).to_numpy(bool)
        groups["truth_iceberg"] = truth["ice_sim"].reindex(groups.index).to_numpy(bool)
        groups["candidates_isdb"] = frame["isdb_sim"].notna().groupby(frame["group"]).mean()
        groups["candidates_iceberg"] = frame["ice_sim"].notna().groupby(frame["group"]).mean()
        groups["lib_max"] = frame.groupby("group")["lib"].max()
        groups["formula"] = ranker_eval.group_rr(frame, frame["formula_score"].to_numpy(np.float64), TAU)
        groups["ranker"] = ranker_eval.group_rr(frame, frame["score"].to_numpy(np.float64), TAU, free=True)
        arms = arm_scores(frame)
        for name, scores in arms.items():
            groups[name] = ranker_eval.group_rr(frame, scores, TAU, free=True)
        per_group.append(groups.reset_index(names="group"))

        subsets = {label: np.ones(len(groups), dtype=bool),
                   f"{label}, seen by ICEBERG": groups["seen"].to_numpy(),
                   f"{label}, not seen by ICEBERG": ~groups["seen"].to_numpy(),
                   f"{label}, truth has an ISDB spectrum": groups["truth_isdb"].to_numpy(),
                   f"{label}, truth without ISDB spectrum": ~groups["truth_isdb"].to_numpy()}
        rows.append(delta(groups, "ranker", "formula", label))  # must reproduce the saved report_a.csv
        for name, mask in subsets.items():
            if not mask.any():
                continue
            rows.append(delta(groups[mask], "reference", "ranker", name))
            for arm in arms:
                if arm != "reference":
                    rows.append(delta(groups[mask], arm, "reference", name))
        log(f"{label}: {len(groups):,} groups, {groups['molecule'].nunique()} molecules "
            f"({groups.loc[~groups['seen'], 'molecule'].nunique()} not seen by ICEBERG); truth with spectrum: ISDB "
            f"{groups['truth_isdb'].mean():.1%}, ICEBERG {groups['truth_iceberg'].mean():.1%}; candidates: ISDB "
            f"{groups['candidates_isdb'].mean():.1%}, ICEBERG {groups['candidates_iceberg'].mean():.1%}")

    summary = pd.DataFrame(rows)
    summary.to_csv(args.out / "summary.csv", index=False)
    pd.concat(per_group, ignore_index=True).to_parquet(args.out / "groups.parquet", index=False)
    print(summary.round(4).to_string(index=False))
    pick = summary[(summary["arm"] == f"ice_{DECIDES}") & (summary["minus"] == "reference")].set_index("slice")["mean"]
    a1, b2 = pick["A1 (class 1)"], pick["B2 (class 2), not seen by ICEBERG"]
    print(f"\na = {DECIDES} (decides), ICEBERG - reference: A1 {a1:+.4f} (>= -0.005: {a1 >= -0.005}); "
          f"B2 not seen {b2:+.4f} (>= 0: {b2 >= 0}) -> step 1 {'OPEN' if a1 >= -0.005 and b2 >= 0 else 'CLOSED'}")


if __name__ == "__main__":
    main()
