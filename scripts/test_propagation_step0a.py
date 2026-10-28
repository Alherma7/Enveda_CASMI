"""Test-to-test propagation, step 0a (sheet docs/research/2026-10-28-test-propagation-sheet.md): premises on today's
ranker tables, no rebuild. Run by the user, after the out-of-fold dump:

    python scripts/train_ranker_gatefree.py --with-report-a --isdb-control --c1-share 0.615 \
        --data-c1t <empty dir> --no-save --tag _tp0a --dump-rows
    python scripts/test_propagation_step0a.py

1. Same ranker: the new out-of-fold scores are compared with the saved v42/v43 reading (results_with_ra_notims_0.615):
   report A / B MRR within 0.002 and the same reciprocal rank for >= 99 % of molecules. A mismatch is a warning here
   (step 0a only needs one consistent run; the saved one was made on Windows) and a stop with --strict-ranker.
2. Same spectra: the query draws are rebuilt with the whole cohort (`iceberg_ranker_posthoc.query_draws`); each
   (molecule, draw) must have the builder's number of spectra (groups.parquet) and the same ISDB coverage, else it
   stops. ISDB values may differ only where a spectrum has a tie at the 256-peak cut (`clean_spectrum` uses an
   unstable argsort, so the kept peaks depend on the machine: the tables were built on Windows); any other
   difference stops it unless --accept-isdb-drift <max> is given. First Mac run: tuning class 2, 56 of 2,431 groups
   differed (max 0.0094), 55 at a tie; the 56th (0.0006) stayed unexplained after the diagnosis (same draws, same
   float32 masses, numba = pure Python, no edge case): accepted by the user with --accept-isdb-drift 0.01.
3. Pseudo-tests = one cohort x one ranker fold x one draw (cohort E: 5 random chunks). In `tuning` 28 % of the molecules
   take the Class-1 regime (drawn among those that have one, seed 0). Neighbours: `src.propagation.neighbours`
   (floor 0.5).
4. P0a: share of molecules with a neighbour whose true structure has Tanimoto >= 0.7 with theirs. Rule on report A
   (all 250 together, per draw): < 5 % -> line discarded; >= 20 % strong; in between, go on.
5. P0b: the oracle term (anchors = true structures of the neighbours) in both forms of the sheet (M ours, N = NAP
   Consensus), order = v43 reference + u * T; per form u chosen on `tuning` folds 0-2; the preferred form = the best
   on folds 0-2; its reading on folds 3-4 decides (>= +0.005 -> step 0b, else stop and ask the user). Information:
   the folds 3-4 reading split by regime, A1, A2, B2, E.

Writes data/processed/test_propagation/step0a/{p0a.csv, p0b.csv, p0b_groups.parquet, run.json}.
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
from src import channel2, config, data, fpnet_data, propagation, ranker, ranker_data, ranker_eval, simlib  # noqa: E402
from src import pool as pool_mod  # noqa: E402
from src import popularity  # noqa: E402
from build_ranker_dataset import ISDB_LIBRARIES  # noqa: E402
from iceberg_ranker_posthoc import query_draws  # noqa: E402

P = config.DATA_PROCESSED_DIR
SAVED = P / "ranker_gfi" / "results_with_ra_notims_0.615"
E180 = P / "ranker_gfi_e180" / "e180.parquet"
BAG = [ROOT / "models" / "ranker" / f"ranker_gf_ra_notims_0.615_s{i}.txt" for i in range(5)]  # kernel v42/v43
POP = P / "popularity" / "pool_popularity.parquet"
TAU = 0.8  # only read by group_rr's non-free paths
ISDB_U, POP_W = 0.25, 0.15  # v43 reference
C1_SHARE_TEST = 0.28
U_GRID = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
SELECT, DECIDE = (0, 1, 2), (3, 4)
P0A_KILL, P0A_STRONG, P0B_GATE = 0.05, 0.20, 0.005
N_FOLDS, DRAWS = 5, 5
FORMS = ("M", "N")  # M = ours (best neighbour, confidence-weighted), N = NAP Consensus as published (sheet v3)
DECIDE_SLICE = "T-decide (tuning folds 3-4)"


def molecule_rr(frame: pd.DataFrame, scores: np.ndarray) -> pd.Series:
    rr = ranker_eval.group_rr(frame, scores, TAU, free=True)
    return rr.groupby(frame.groupby("group")["molecule"].first().reindex(rr.index).to_numpy()).mean()


def check_same_ranker(new: pd.DataFrame, log, strict: bool) -> dict:
    out = {}
    for label, saved_file, regime, cohort in (("A2", "oof_rows_report_a.parquet", "class2_report_a", None),
                                              ("A1", "oof_rows_report_a.parquet", "class1_report_a", None),
                                              ("B2", "oof_rows_report_b.parquet", "class2", "report_b")):
        saved = pd.read_parquet(SAVED / saved_file)
        saved = saved[saved["regime"] == regime]
        sel = new["regime"] == regime
        if cohort:
            sel &= new["cohort"] == cohort
        mine = new[sel]
        a, b = molecule_rr(mine, mine["score"].to_numpy()), molecule_rr(saved, saved["score"].to_numpy())
        same = float((a - b.reindex(a.index)).abs().lt(1e-9).mean())
        diff = float(a.mean() - b.mean())
        out[label] = {"mrr_new": float(a.mean()), "mrr_saved": float(b.mean()), "same_rr_share": same}
        log(f"same ranker {label}: MRR {a.mean():.4f} vs saved {b.mean():.4f}, same RR {same:.1%}")
        if abs(diff) > 0.002 or same < 0.99:
            message = f"{label}: the new out-of-fold run does not reproduce the saved one ({out[label]})"
            if strict:
                raise SystemExit(message)
            log(f"WARNING {message}; step 0a only needs one consistent run (the hard check is step 0b's)")
            out[label]["drift"] = True
    return out


def check_draws(groups: pd.DataFrame, queries: dict, label: str) -> None:
    """Same draws: every (molecule, draw) of the builder's groups table (all groups, with or without candidate rows) is
    rebuilt with the same number of spectra, and nothing else is."""
    want = {(m, int(d)): int(n) for m, d, n in groups[["molecule", "draw", "n_spectra"]].itertuples(index=False)}
    got = {key: len(rows) for key, rows in queries.items()}
    if want != got:
        bad = [k for k in set(want) | set(got) if want.get(k) != got.get(k)]
        raise SystemExit(f"{label}: rebuilt draws differ from the table's groups in {len(bad)} cases, e.g. {bad[:3]}")


def tie_at_cut(rows: pd.DataFrame, max_peaks: int = 256, floor: float = 0.002) -> bool:
    """Does any spectrum keep its top `max_peaks` peaks across a tie (as `similarity.clean_spectrum` filters them)?
    There the unstable `np.argsort` may keep different peaks on different machines / numpy builds."""
    for mz, it, prec in zip(rows["ms2_mzs"], rows["ms2_normalized_intensities"], rows["precursor_mz"]):
        mz, it = np.asarray(mz, dtype=np.float64), np.asarray(it, dtype=np.float64)
        it = it[mz <= float(prec) + 2.0] if not np.isnan(prec) else it
        if len(it) == 0 or it.max() <= 0:
            continue
        it = np.sort(it[it >= floor * it.max()])[::-1]
        if len(it) > max_peaks and it[max_peaks - 1] == it[max_peaks]:
            return True
    return False


def check_isdb(frame: pd.DataFrame, queries: dict, isdb, label: str, accept_drift: float | None = None) -> dict:
    """Coverage must be identical (else stop). Value differences > 1e-5 are accepted where a query spectrum has a tie
    at the 256-peak cut (machine-dependent peak choice); other differences stop the run unless `accept_drift` is set
    and none exceeds it (then a warning, recorded in the stats)."""
    keys, stored = frame["candidate"].to_numpy(), frame["isdb_sim"].to_numpy(np.float64)
    molecule, draw = frame["molecule"].to_numpy(), frame["draw"].to_numpy()
    start, n_groups, n_diff, n_tie, worst, unexplained = 0, 0, 0, 0, 0.0, []
    for size in ranker.group_sizes(frame["group"].to_numpy()):
        part = slice(start, start + size)
        rows = queries[(molecule[start], int(draw[start]))]
        again = isdb.max_similarities(keys[part], isdb.queries(rows))
        if not np.array_equal(np.isnan(again), np.isnan(stored[part])):
            raise SystemExit(f"{label}: {molecule[start]} draw {draw[start]}: ISDB coverage differs from the table")
        covered = ~np.isnan(again)
        diff = float(np.abs(again[covered] - stored[part][covered]).max()) if covered.any() else 0.0
        n_groups += 1
        if diff > 1e-5:
            n_diff += 1
            worst = max(worst, diff)
            if tie_at_cut(rows):
                n_tie += 1
            else:
                unexplained.append((molecule[start], int(draw[start]), diff))
        start += size
    stats = {"groups": n_groups, "differing": n_diff, "differing_with_tie": n_tie, "max_difference": worst,
             "unexplained": [list(u) for u in unexplained]}
    if unexplained and accept_drift is not None and max(u[2] for u in unexplained) <= accept_drift:
        print(f"WARNING {label}: {len(unexplained)} groups differ without a tie at the peak cut, all <= {accept_drift} "
              f"(accepted with --accept-isdb-drift): {unexplained[:5]}", flush=True)
    elif unexplained:
        raise SystemExit(f"{label}: isdb_sim differs without a tie at the peak cut in {len(unexplained)} groups, "
                         f"e.g. {unexplained[:3]} ({stats})")
    return stats


def reference(frame: pd.DataFrame, pop: dict) -> np.ndarray:
    """v43: z(ranker) + 0.25 z(ISDB) + 0.15 popularity, within each group."""
    score, isdb = frame["score"].to_numpy(np.float64), frame["isdb_sim"].to_numpy(np.float64)
    p = np.array([pop.get(k, 0.0) for k in frame["candidate"].to_numpy()])
    out, start = np.empty(len(frame)), 0
    for size in ranker.group_sizes(frame["group"].to_numpy()):
        part = slice(start, start + size)
        out[part] = channel2.standardize(score[part]) + ISDB_U * simlib.zscore(isdb[part]) + POP_W * p[part]
        start += size
    return out


def oracle_terms(frame: pd.DataFrame, neigh: dict, cohort: str, truth_fp: dict, pool) -> dict:
    """{form: (T per row, touched per row)} with the neighbours' TRUE structures as the anchors' only candidate:
    form M (`propagation.term`, pi = 1) and form N (`propagation.term_nap`). Touched = T varies within its group."""
    keys, molecule, draw = frame["candidate"].to_numpy(), frame["molecule"].to_numpy(), frame["draw"].to_numpy()
    out = {form: (np.zeros(len(frame)), np.zeros(len(frame), dtype=bool)) for form in FORMS}
    start = 0
    for size in ranker.group_sizes(frame["group"].to_numpy()):
        part = slice(start, start + size)
        near = [(n.sim, truth_fp[n.molecule][None, :])
                for n in neigh.get((cohort, molecule[start], int(draw[start])), []) if n.molecule in truth_fp]
        if near:
            fps = pool.fingerprints[[pool.row_of[k] for k in keys[part]]]
            values = {"M": propagation.term(fps, [(s, a, np.ones(1)) for s, a in near]),
                      "N": propagation.term_nap(fps, near)}
            for form, (t, touched) in out.items():
                t[part] = values[form]
                touched[part] = np.ptp(values[form]) > 0
        start += size
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof", type=Path, default=P / "ranker_gfi" / "results_tp0a")
    parser.add_argument("--out", type=Path, default=P / "test_propagation" / "step0a")
    parser.add_argument("--accept-isdb-drift", type=float, default=None,
                        help="accept ISDB differences without a tie at the peak cut up to this size (user decision "
                             "2026-10-28: 0.01, after the diagnosis in scripts/test_propagation_isdb_diag.py)")
    parser.add_argument("--strict-ranker", action="store_true",
                        help="stop if the out-of-fold run does not reproduce the saved one (default: warn; step 0b is strict)")
    args = parser.parse_args(argv)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)  # noqa: E731
    args.out.mkdir(parents=True, exist_ok=True)

    new = pd.read_parquet(args.oof / "oof_rows_all.parquet")
    folds = json.loads((args.oof / "folds.json").read_text())
    same = check_same_ranker(new, log, args.strict_ranker)

    meta = data.load_metadata(config.TRAIN_PARQUET)
    present = set(meta["inchikey14"])
    cohorts = fpnet_data.load_cohorts()
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
    pool = pool_mod.load_pool()
    isdb = simlib.load(ISDB_LIBRARIES)
    pop = popularity.load(POP)
    keys = {c: [k for k in cohorts[c] if k in present] for c in ("tuning", "report_a", "report_b")}
    keys["e180"] = ranker_data.e180_only(meta, cohorts["internal_val"])
    q2 = {c: query_draws(meta, keys[c], c, False, counts) for c in keys}
    q1 = {c: query_draws(meta, keys[c], c, True, counts) for c in ("tuning", "report_a")}
    log("query draws rebuilt: " + ", ".join(f"{c} {len(q):,}" for c, q in q2.items()))
    # report A neighbours use the Class-2 draws for both regimes: valid only if the two draws are the same rows
    assert q1["report_a"].keys() == q2["report_a"].keys() and all(
        q1["report_a"][key].index.equals(q2["report_a"][key].index) for key in q2["report_a"]), \
        "report A: Class-1 and Class-2 query draws differ"

    frames = {("tuning", 2): new[(new["regime"] == "class2") & (new["cohort"] == "tuning")],
              ("tuning", 1): new[(new["regime"] == "class1_np") & (new["cohort"] == "tuning")],
              ("report_a", 2): new[new["regime"] == "class2_report_a"],
              ("report_a", 1): new[new["regime"] == "class1_report_a"],
              ("report_b", 2): new[(new["regime"] == "class2") & (new["cohort"] == "report_b")]}
    e180 = pd.read_parquet(E180)
    e180["score"] = ranker.predict(ranker.load_bag(BAG), e180)
    frames[("e180", 2)] = e180
    group_tables = {("tuning", 2): P / "ranker_gfi", ("tuning", 1): P / "ranker_gfi_c1",
                    ("report_a", 2): P / "ranker_gfi", ("report_a", 1): P / "ranker_gfi_c1",
                    ("report_b", 2): P / "ranker_gfi", ("e180", 2): P / "ranker_gfi_e180"}
    isdb_check = {}
    for (cohort, cls), frame in frames.items():
        label = f"{cohort} class {cls}"
        g = pd.read_parquet(group_tables[(cohort, cls)] / "groups.parquet")
        check_draws(g[g["cohort"] == cohort], (q1 if cls == 1 else q2)[cohort], label)
        isdb_check[label] = check_isdb(frame, (q1 if cls == 1 else q2)[cohort], isdb, label, args.accept_isdb_drift)
        log(f"same spectra {label}: draws identical; ISDB {isdb_check[label]}")

    rng = np.random.default_rng(0)
    eligible = sorted({m for m, _d in q1["tuning"]})
    n1 = min(round(C1_SHARE_TEST * len(keys["tuning"])), len(eligible))
    class1_tuning = set(rng.choice(eligible, size=n1, replace=False).tolist())
    e_order = np.random.default_rng(0).permutation(len(keys["e180"]))
    fold_of = dict(folds)
    fold_of.update({keys["e180"][i]: j % N_FOLDS for j, i in enumerate(e_order)})
    log(f"tuning: {len(class1_tuning)} of {len(keys['tuning'])} molecules in the Class-1 regime "
        f"({len(eligible)} eligible)")

    def member_rows(cohort, molecule, d):
        source = q1 if cohort == "tuning" and molecule in class1_tuning else q2
        return source[cohort].get((molecule, d))

    neigh, sets = {}, []
    for cohort in ("tuning", "report_a", "report_b", "e180"):
        for k in range(N_FOLDS):
            for d in range(DRAWS):
                members = {m: r for m in keys[cohort] if fold_of.get(m) == k
                           and (r := member_rows(cohort, m, d)) is not None}
                for m, nb in propagation.neighbours(members).items():
                    neigh[(cohort, m, d)] = nb
                sets.append({"cohort": cohort, "fold": k, "draw": d, "n": len(members)})
    together = {}
    for d in range(DRAWS):
        members = {m: r for m in keys["report_a"] if (r := q2["report_a"].get((m, d))) is not None}
        together.update({(m, d): nb for m, nb in propagation.neighbours(members).items()})
    log(f"neighbours computed for {len(sets)} pseudo-tests "
        f"(median size {int(np.median([s['n'] for s in sets]))})")

    truth_fp = {k: pool.fingerprints[pool.row_of[k]] for ks in keys.values() for k in ks if k in pool.row_of}
    missing = sum(k not in truth_fp for ks in keys.values() for k in ks)
    assert missing == 0, f"{missing} cohort structures are not in the pool (P0a / the oracle need their fingerprint)"

    def p0a_rows(label, items):
        rel = pd.DataFrame([{"molecule": m, "any": len(nb) > 0, "relative": propagation.has_relative(nb, truth_fp, m)}
                            for (m, _d), nb in items])
        rel = rel.dropna(subset=["relative"])
        per_mol = rel.groupby("molecule")[["any", "relative"]].mean()
        return {"slice": label, "molecules": len(per_mol), "share_with_neighbour": float(per_mol["any"].mean()),
                "share_with_relative": float(per_mol["relative"].astype(float).mean())}

    p0a = [p0a_rows("report_a (250 together)", together.items())]
    for d in range(DRAWS):
        p0a.append(p0a_rows(f"report_a (250 together), draw {d}", [(k, nb) for k, nb in together.items() if k[1] == d]))
    for cohort in ("tuning", "report_a", "report_b", "e180"):
        p0a.append(p0a_rows(f"{cohort} (fold sets)", [((m, d), nb) for (c, m, d), nb in neigh.items() if c == cohort]))
    p0a = pd.DataFrame(p0a)
    p0a.to_csv(args.out / "p0a.csv", index=False)
    log("P0a:\n" + p0a.round(4).to_string(index=False))

    tuning_frame = pd.concat([frames[("tuning", 2)][~frames[("tuning", 2)]["molecule"].isin(class1_tuning)],
                              frames[("tuning", 1)][frames[("tuning", 1)]["molecule"].isin(class1_tuning)]],
                             ignore_index=True)
    tuning_fold = tuning_frame["molecule"].map(fold_of).to_numpy()
    decide_frame = tuning_frame[np.isin(tuning_fold, DECIDE)]
    decide_c1 = decide_frame["molecule"].isin(class1_tuning).to_numpy()
    slices = {"T-select (tuning folds 0-2)": ("tuning", tuning_frame[np.isin(tuning_fold, SELECT)]),
              DECIDE_SLICE: ("tuning", decide_frame),
              "T-decide, class 2 only (info)": ("tuning", decide_frame[~decide_c1]),
              "T-decide, class 1 only (info)": ("tuning", decide_frame[decide_c1]),
              "A2": ("report_a", frames[("report_a", 2)]), "A1": ("report_a", frames[("report_a", 1)]),
              "B2": ("report_b", frames[("report_b", 2)]), "E2": ("e180", frames[("e180", 2)])}
    scored = {label: {"molecules": int(f["molecule"].nunique()),
                      "class1_molecules": int(f["molecule"].isin(class1_tuning).groupby(f["molecule"]).first().sum())
                      if c == "tuning" else None}
              for label, (c, f) in slices.items()}
    log("scored molecules per slice: " + json.dumps(scored))
    rows, groups = [], []
    for label, (cohort, frame) in slices.items():
        frame = frame.reset_index(drop=True)
        base = reference(frame, pop)
        base_rr = molecule_rr(frame, base)
        for form, (t, touched) in oracle_terms(frame, neigh, cohort, truth_fp, pool).items():
            touched_groups = pd.Series(touched).groupby(frame["group"].to_numpy()).first()
            for u in U_GRID:
                rr = molecule_rr(frame, base + u * t)
                rows.append({"slice": label, "form": form, "u": u, **ranker_eval.paired_delta(rr, base_rr),
                             "reference_mrr": float(base_rr.mean()), "touched_groups": float(touched_groups.mean())})
            groups.append(pd.DataFrame({"slice": label, "form": form, "group": touched_groups.index,
                                        "touched": touched_groups.to_numpy()}))
    p0b = pd.DataFrame(rows)
    p0b.to_csv(args.out / "p0b.csv", index=False)
    pd.concat(groups, ignore_index=True).to_parquet(args.out / "p0b_groups.parquet", index=False)
    log("P0b (oracle anchors):\n" + p0b.round(4).to_string(index=False))

    sel = p0b[p0b["slice"].str.startswith("T-select")]
    u_star = {form: float(sel.loc[sel[sel["form"] == form]["mean"].idxmax(), "u"]) for form in FORMS}
    best_select = {form: float(sel[(sel["form"] == form) & (sel["u"] == u)]["mean"].iloc[0]) for form, u in u_star.items()}
    preferred = max(FORMS, key=lambda form: best_select[form])
    picks = {form: p0b[(p0b["form"] == form) & (p0b["u"] == u)].set_index("slice") for form, u in u_star.items()}
    decide = float(picks[preferred].loc[DECIDE_SLICE, "mean"])
    share_a = float(p0a.loc[0, "share_with_relative"])
    per_draw = p0a[p0a["slice"].str.contains("draw")]["share_with_relative"]
    p0a_verdict = ("LINE DISCARDED (< 5 %; failure 1 of 2, tell the user before closing)" if share_a < P0A_KILL else
                   "strong (>= 20 %)" if share_a >= P0A_STRONG else "go on (5-20 %)")
    p0b_verdict = ("go to step 0b" if decide >= P0B_GATE else
                   "STOP: local cohorts cannot measure the benefit (not a failure; ask the user)")
    print(f"\nP0a report A (250 together): {share_a:.1%} with a relative (draws {per_draw.min():.1%}-"
          f"{per_draw.max():.1%}) -> {p0a_verdict}")
    for form in FORMS:
        d = picks[form].loc[DECIDE_SLICE]
        print(f"P0b form {form}: u* = {u_star[form]} (tuning folds 0-2: {best_select[form]:+.4f}); tuning folds 3-4 "
              f"{d['mean']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]; info: "
              + "; ".join(f"{s} {picks[form].loc[s, 'mean']:+.4f}" for s in
                          ("T-decide, class 2 only (info)", "T-decide, class 1 only (info)", "A2", "A1", "B2", "E2")))
    print(f"preferred form (tuning folds 0-2): {preferred}; its tuning folds 3-4 ceiling {decide:+.4f} -> {p0b_verdict}")
    (args.out / "run.json").write_text(json.dumps({
        "same_ranker": same, "isdb_check": isdb_check, "class1_tuning": len(class1_tuning), "eligible_class1": len(eligible),
        "scored": scored, "truth_fp_missing": missing, "pseudo_tests": sets, "u_star": u_star,
        "best_select": best_select, "preferred_form": preferred, "p0a_report_a": share_a,
        "p0a_report_a_draws": per_draw.tolist(), "p0a_verdict": p0a_verdict, "p0b_decide": decide,
        "p0b_verdict": p0b_verdict, "seconds": round(time.time() - t0)}, indent=1))


if __name__ == "__main__":
    main()
