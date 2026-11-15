"""GLACIER as a package piece, local check (sheet docs/research/2026-11-15-glacier-package-check-sheet.md).

Step 0 (reproduction): the 2026-10-13 deciding arm, reference v35 (saved OOF `results_with_ra_ctrl_rb` + 0.25 z(ISDB))
+ 0.5 z(GLACIER) inside the 40 best, must give the same "minus reference" means as the saved summary (4 decimals).
Then, on the v43 reference (saved NOTIMS OOF score + 0.25 z(ISDB) + 0.15 popularity, the local form of the kernel):
  gl_np_0.5   + 0.5 z(GLACIER) in the 40 best, precursor peak removed from query and simulated spectra   (decides)
  gl_0.5      the same with the precursor peak                                                         (information)
  gl_np_1.0   weight 1.0, precursor peak removed                                                       (information)
Cuts: A1, A2, A2 not seen, B2 not seen; "not seen" = the key is in no fold of MassSpecGym (train, val or test).

    python scripts/glacier_package_check.py --old-summary <copy of the 2026-10-13 summary.csv> --out <dir>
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
from src import channel2, config, data, fpnet_data, popularity, ranker, ranker_eval, simlib  # noqa: E402
from build_ranker_dataset import ISDB_LIBRARIES  # noqa: E402
from glacier_ranker_posthoc import ADDUCT, GLACIER, WINDOW  # noqa: E402
from iceberg_ranker_posthoc import ISDB_U, SLICES, query_draws  # noqa: E402
from isdb_ranker_posthoc import TAU, aligned  # noqa: E402

P = config.DATA_PROCESSED_DIR
V35_OOF = P / "ranker_gfi" / "results_with_ra_ctrl_rb"
V43_OOF = P / "ranker_gfi" / "results_with_ra_notims_0.615"
POP_FILE = P / "popularity" / "pool_popularity.parquet"
POP_W = 0.15
MSG_TSV = ROOT / "data" / "external" / "msg_dl" / "MassSpecGym.tsv"
PRECURSOR_DA = 0.02
ARMS = {"gl_np_0.5": (0.5, True), "gl_0.5": (0.5, False), "gl_np_1.0": (1.0, True)}
DECIDES = "gl_np_0.5"
HARM_A1, HARM_B2_UNSEEN = -0.005, -0.010
OLD_GROUPS = P / "glacier" / "ranker_posthoc" / "groups.parquet"


def drop_precursor(mzs, intensities, precursor_mz):
    """Peaks farther than PRECURSOR_DA from the precursor m/z (arrays)."""
    mz, it = np.asarray(mzs, dtype=np.float64), np.asarray(intensities, dtype=np.float64)
    keep = np.abs(mz - float(precursor_mz)) > PRECURSOR_DA
    return mz[keep], it[keep]


def without_precursor_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Spectra rows (ms2_mzs, ms2_normalized_intensities, precursor_mz) with the precursor peak removed; intensities
    are re-scaled to max 1 where peaks remain."""
    out = frame.copy()
    mzs, its = [], []
    for mz, it, prec in zip(frame["ms2_mzs"], frame["ms2_normalized_intensities"], frame["precursor_mz"]):
        m, i = drop_precursor(mz, it, prec)
        mzs.append(m)
        its.append(i / i.max() if len(i) and i.max() > 0 else i)
    out["ms2_mzs"], out["ms2_normalized_intensities"] = mzs, its
    return out


def glacier_similarities(frame, queries, isdb, glacier, glacier_np, label) -> pd.DataFrame:
    """`gl_sim` (with the precursor peak) and `gl_np_sim` (without) per candidate row, against the molecule's [M+H]+
    queries; raises unless the rebuilt queries reproduce the stored `isdb_sim` (as glacier_ranker_posthoc)."""
    n = len(frame)
    gl, gl_np, worst = np.full(n, np.nan), np.full(n, np.nan), 0.0
    keys, stored = frame["candidate"].to_numpy(), frame["isdb_sim"].to_numpy(np.float64)
    molecule, draw, n_spectra = frame["molecule"].to_numpy(), frame["draw"].to_numpy(), frame["n_spectra"].to_numpy()
    start = 0
    for size in ranker.group_sizes(frame["group"].to_numpy()):
        part = slice(start, start + size)
        g = queries[(molecule[start], int(draw[start]))]
        if len(g) != int(n_spectra[start]):
            raise ValueError(f"{label}: {molecule[start]} draw {draw[start]}: query count differs from the table")
        again = isdb.max_similarities(keys[part], isdb.queries(g))
        if not np.array_equal(np.isnan(again), np.isnan(stored[part])):
            raise ValueError(f"{label}: {molecule[start]} draw {draw[start]}: ISDB coverage differs from the table")
        covered = ~np.isnan(again)
        if covered.any():
            worst = max(worst, float(np.abs(again[covered] - stored[part][covered]).max()))
        mh_rows = g[(g["adduct"] == ADDUCT).to_numpy()]
        gl[part] = glacier.max_similarities(keys[part], simlib.query_spectra(mh_rows, 1.0))
        gl_np[part] = glacier_np.max_similarities(keys[part], simlib.query_spectra(without_precursor_frame(mh_rows), 1.0))
        start += size
    if worst > 1e-5:
        raise ValueError(f"{label}: rebuilt queries do not reproduce isdb_sim (max difference {worst:.2g})")
    return frame.assign(gl_sim=gl, gl_np_sim=gl_np)


def scores_of(frame: pd.DataFrame, reference: np.ndarray) -> dict:
    """{arm: score per row} on `reference` (per-group scores), the GLACIER term inside the reference's first WINDOW."""
    mass_error = frame["mass_error_da"].to_numpy(np.float64)
    sims = {"gl_sim": frame["gl_sim"].to_numpy(np.float64), "gl_np_sim": frame["gl_np_sim"].to_numpy(np.float64)}
    out = {"ref": reference.copy(), **{name: np.empty(len(frame)) for name in ARMS}}
    start = 0
    for size in ranker.group_sizes(frame["group"].to_numpy()):
        part = slice(start, start + size)
        order = ranker.order_candidates_free(reference[part], mass_error[part])
        for name, (weight, no_prec) in ARMS.items():
            sim = sims["gl_np_sim" if no_prec else "gl_sim"][part]
            out[name][part] = simlib.window_rerank(reference[part], order, [(weight, sim)], WINDOW)
        start += size
    return out


def reference_scores(frame: pd.DataFrame, pop: np.ndarray | None) -> np.ndarray:
    """z(saved OOF score) + ISDB_U z(ISDB) per group (+ POP_W popularity when `pop` is given): v35 / v43."""
    score, isdb = frame["score"].to_numpy(np.float64), frame["isdb_sim"].to_numpy(np.float64)
    out, start = np.empty(len(frame)), 0
    for size in ranker.group_sizes(frame["group"].to_numpy()):
        part = slice(start, start + size)
        out[part] = channel2.standardize(score[part]) + ISDB_U * simlib.zscore(isdb[part])
        start += size
    return out if pop is None else out + POP_W * pop


def per_molecule(frame: pd.DataFrame, arms: dict) -> pd.DataFrame:
    """Mean RR over a molecule's draws, one column per arm."""
    molecule = frame.groupby("group")["molecule"].first()
    cols = {}
    for name, s in arms.items():
        rr = ranker_eval.group_rr(frame, s, TAU, free=True)
        cols[name] = rr.groupby(molecule.reindex(rr.index).to_numpy()).mean()
    return pd.DataFrame(cols)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-summary", type=Path, required=True, help="the 2026-10-13 summary.csv (step 0)")
    parser.add_argument("--old-groups", type=Path, default=OLD_GROUPS, help="the 2026-10-13 groups.parquet (step 0)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)  # noqa: E731

    isdb, glacier = simlib.load(ISDB_LIBRARIES), simlib.load(GLACIER)
    np_path = args.out / "glacier_library_pos_noprec.parquet"
    without_precursor_frame(pd.read_parquet(GLACIER)).to_parquet(np_path, index=False)
    glacier_np = simlib.load(np_path)
    msg = pd.read_csv(MSG_TSV, sep="\t", usecols=["inchikey", "fold"])
    msg_keys = set(msg["inchikey"].str[:14])
    log(f"GLACIER {len(glacier):,} structures; MassSpecGym {len(msg_keys):,} keys in any fold "
        f"({msg['fold'].value_counts().to_dict()})")
    pop_map = popularity.load(POP_FILE)
    cohorts = fpnet_data.load_cohorts()
    meta = data.load_metadata(config.TRAIN_PARQUET)
    present = set(meta["inchikey14"])
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
    dirs = {"data": P / "ranker_gfi", "data_c1": P / "ranker_gfi_c1"}

    old = pd.read_csv(args.old_summary)
    old = old[(old["arm"] == f"gl_w{WINDOW}_0.5") & (old["minus"] == "reference")].set_index("slice")["mean"]
    old_groups = pd.read_parquet(args.old_groups, columns=["slice", "group", "reference", f"gl_w{WINDOW}_0.5"])
    rows, repro = [], []
    for label, cohort, class1, source, saved_file, regime in SLICES:
        table = pd.read_parquet(dirs[source] / f"{cohort}.parquet")
        keys = [k for k in cohorts[cohort] if k in present]
        queries = query_draws(meta, keys, cohort, class1, counts)
        v35 = aligned((s := pd.read_parquet(V35_OOF / saved_file))[s["regime"] == regime], table, label)
        v35 = glacier_similarities(v35, queries, isdb, glacier, glacier_np, label)
        s35 = scores_of(v35, reference_scores(v35, None))
        m35 = per_molecule(v35, s35)
        got = float((m35["gl_0.5"] - m35["ref"]).mean())
        before = old_groups[old_groups["slice"] == label].set_index("group")
        groups_differ = 0
        for mine, theirs in (("ref", "reference"), ("gl_0.5", f"gl_w{WINDOW}_0.5")):
            rr = ranker_eval.group_rr(v35, s35[mine], TAU, free=True)
            if not rr.index.equals(before.index.sort_values()) and set(rr.index) != set(before.index):
                raise ValueError(f"{label}: group ids differ from {args.old_groups}")
            groups_differ += int((~np.isclose(rr.reindex(before.index).to_numpy(), before[theirs].to_numpy(),
                                              atol=1e-9)).sum())
        repro.append({"slice": label, "now": got, "2026-10-13": float(old.get(label, np.nan)),
                      "groups_differing": groups_differ})
        log(f"{label} step 0: gl_w40_0.5 - v35 {got:+.5f} (2026-10-13: {old.get(label, np.nan):+.5f})")

        v43 = aligned((s := pd.read_parquet(V43_OOF / saved_file))[s["regime"] == regime], table, label)
        if not np.array_equal(v35["candidate"].to_numpy(), v43["candidate"].to_numpy()):
            raise ValueError(f"{label}: v35 and v43 rows are not in the same order")
        v43 = v43.assign(gl_sim=v35["gl_sim"].to_numpy(), gl_np_sim=v35["gl_np_sim"].to_numpy())
        pop = v43["candidate"].map(pop_map).fillna(0.0).to_numpy(np.float64)
        m43 = per_molecule(v43, scores_of(v43, reference_scores(v43, pop)))
        unseen = ~m43.index.isin(msg_keys)
        cuts = {label: np.ones(len(m43), bool), f"{label}, not seen": unseen}
        for cut, mask in cuts.items():
            for arm in ARMS:
                rows.append({"slice": cut, "arm": arm, "base_mrr": float(m43.loc[mask, "ref"].mean()),
                             **ranker_eval.paired_delta(m43.loc[mask, arm], m43.loc[mask, "ref"])})
        log(f"{label}: {len(m43)} molecules, {int(unseen.sum())} not seen by MassSpecGym; v43 ref MRR "
            f"{m43['ref'].mean():.4f}")

    repro = pd.DataFrame(repro)
    summary = pd.DataFrame(rows)
    repro.to_csv(args.out / "step0_reproduction.csv", index=False)
    print(repro.round(5).to_string(index=False))
    if repro["groups_differing"].sum() > 0 or not np.allclose(repro["now"], repro["2026-10-13"], atol=5e-5):
        summary.to_csv(args.out / "summary_UNREAD.csv", index=False)  # kept for the diagnosis, not printed
        print("\nSTEP 0 FAILS: the 2026-10-13 numbers are not reproduced group by group; no reading.")
        return
    summary.to_csv(args.out / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    pick = summary[summary["arm"] == DECIDES].set_index("slice")
    a1 = pick.loc["A1 (class 1)"]
    harm_cuts = ["A2 (class 2)", "A2 (class 2), not seen", "B2 (class 2), not seen"]
    b2u = pick.loc["B2 (class 2), not seen"]
    harm = (a1["mean"] < HARM_A1 or b2u["mean"] < HARM_B2_UNSEEN
            or any(pick.loc[c, "ci_high"] < 0 for c in harm_cuts))
    print(f"\n{DECIDES}: A1 {a1['mean']:+.4f} (harm < {HARM_A1}); B2 not seen mean harm < {HARM_B2_UNSEEN}; "
          + "; ".join(f"{c} {pick.loc[c, 'mean']:+.4f} [{pick.loc[c, 'ci_low']:+.4f}, {pick.loc[c, 'ci_high']:+.4f}]"
                      for c in harm_cuts)
          + f" -> {'OUT of the package (failure 1 of 2)' if harm else 'ENTERS the package'}")


if __name__ == "__main__":
    main()
