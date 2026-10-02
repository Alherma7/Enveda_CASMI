"""ISDB as a simulated spectral library on report A (decision log section 5, item 4; pre-registered 2026-10-02).

Each candidate with an ISDB v5 CFM-ID spectrum ([M+H]+, energySum) gets the max entropy similarity of the
molecule's positive query spectra against it, centred on the mean of the window's covered candidates (uncovered
= 0, so being in LOTUS adds nothing). The shipped score (R1+R2, v = 4) plus u x term is compared, per molecule
and paired, with the shipped score alone, on notebook 05's report-A draws (A2 Class-2, A1 Class-1 conditions).

    python scripts/isdb_library_report_a.py [--cohort A|B] [--limit N]

--cohort B: report B (notebook 05's B2 draws, Class-2 condition only), the confirmation run.

The full MGF is used (evaluation structures included): ISDB is a simulator's output, available the same way for
the hidden test. Parsed spectra are cached in data/processed/isdb/isdb_library.parquet.
"""
import argparse
import dataclasses
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import channel2, class2eval, config, data, evaluate, fastsim, fpnet, fpnet_data, isdb, similarity  # noqa: E402
from src import pool as pool_mod  # noqa: E402
from src import spectra_store  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from compare_fpnet_report_a import DIAG, P_CLASS1, SPEC_COLS, V, averaged_logits  # noqa: E402

MGF = ROOT / "data" / "external" / "isdb" / "isdb_lotus_pos_energySum.mgf"
CACHE = config.DATA_PROCESSED_DIR / "isdb" / "isdb_library.parquet"
SHIPPED = [("models/fpnet/s_ctr_aug/best.pt", "single"), ("models/fpnet/m_ctr_aug/best.pt", "merged")]
U_GRID = (0.5, 1.0, 2.0, 4.0, 8.0)  # pre-registered (decision log section 5, item 4)
U_EXPLORATORY = (16.0, 32.0)  # added after the smoke run showed the term's scale is small; NOT for the decision
TOLERANCE = 0.01  # Da, as Channel 1


def clean(mz, it, precursor_mz):
    return similarity.clean_spectrum(np.asarray(mz, dtype=np.float64), np.asarray(it, dtype=np.float64),
                                     precursor_mz=float(precursor_mz))


def load_library():
    """(PeakStore, {inchikey14: row}); one spectrum per structure (the first record)."""
    if not CACHE.exists():
        frame, skipped = isdb.parse_mgf(MGF)
        frame = frame.drop_duplicates("inchikey14")
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        frame[["inchikey14", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]].to_parquet(CACHE)
        print(f"parsed ISDB: {len(frame):,} structures ({skipped:,} records skipped)", flush=True)
    frame = pd.read_parquet(CACHE)
    cleaned = [clean(m, i, p) for m, i, p in zip(frame["ms2_mzs"], frame["ms2_normalized_intensities"],
                                                 frame["precursor_mz"])]
    store = fastsim.pack_spectra([c[0] for c in cleaned], [c[1] for c in cleaned])
    return store, {key: i for i, key in enumerate(frame["inchikey14"])}


def isdb_term(cand_keys, queries, store, row_of) -> tuple[np.ndarray, np.ndarray]:
    """(centred term, covered mask) per candidate."""
    rows = np.array([row_of.get(k, -1) for k in cand_keys], dtype=np.int64)
    covered = rows >= 0
    term = np.zeros(len(cand_keys))
    if covered.sum() < 2 or not queries:
        return term, covered
    sims = np.max([fastsim.score_many(qm, qp, store, rows[covered], tolerance=TOLERANCE) for qm, qp in queries], axis=0)
    term[covered] = sims - sims.mean()
    return term, covered


def rr_with_term(mol, params, term, u) -> float:
    """`class2eval.channel2_rr` for one molecule with u x term added to the ungated candidates."""
    inside = np.flatnonzero(mol.analog_distance <= params.analog_window_da)[: params.n_analog]
    if len(inside):
        analog = (mol.tanimoto[:, inside] * (mol.analog_sims[inside] ** params.sim_power)[None, :]).max(axis=1)
    else:
        analog = np.zeros(len(mol.lib))
    score = channel2.combined_score(mol.lib, analog, params, channel2.fp_term_z(mol.fp, mol.mist))
    score = np.where(mol.lib >= params.gate_tau, score, score + u * term)
    order = np.lexsort((mol.mass_error, -score))
    rank = int(np.flatnonzero(order == mol.truth_position)[0]) + 1
    return 1.0 / rank if rank <= config.TOPN else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="molecules per draw (smoke test only)")
    parser.add_argument("--cohort", choices=("A", "B"), default="A")
    args = parser.parse_args()

    store, row_of = load_library()
    pool = pool_mod.load_pool()
    fp_packed = pool_mod.load_fpnet_fingerprints(name="fp_fpnet.npy")
    models = [(fpnet.load_checkpoint(ROOT / ck, "cpu")[0], view) for ck, view in SHIPPED]
    if args.cohort == "A":
        held, libs, tags = fpnet_data.load_cohorts()["report_a"], (class2eval.REPORT_LIB,), ("A2", "A1")
        excl = {"A2": class2eval.pool_exclusions(set(held), pool), "A1": frozenset()}
    else:
        held, libs, tags = fpnet_data.load_cohorts()["report_b"], class2eval.REPORT_B_LIBS, ("B2",)
        excl = {"B2": class2eval.pool_exclusions(set(held), pool)}
    runs, index = {}, {}
    for tag in tags:
        with open(DIAG / f"runs_{tag}.pkl", "rb") as fh:
            runs[tag], index[tag] = pickle.load(fh)
        if args.limit:
            for run in runs[tag]:
                run["evidence"] = dict(list(run["evidence"].items())[:args.limit])
    meta = data.load_metadata(config.TRAIN_PARQUET)
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
    query_pool = meta.index[meta["inchikey14"].isin(set(held)) & meta["ingest_lib"].isin(libs)]
    params = dataclasses.replace(channel2.SHIPPED_PARAMS, v=V)

    rows, coverage, t0 = [], [], time.time()
    for d in range(len(runs[tags[0]])):
        q = data.load_rows_by_position(config.TRAIN_PARQUET, class2eval.sample_query_rows(meta, query_pool, counts, seed=d),
                                       columns=SPEC_COLS)
        q["molecule_id"] = q["inchikey14"]
        n_spec = q.groupby("molecule_id").size().to_dict()
        for tag in tags:
            assert all(n_spec[m] == runs[tag][d]["n_spectra"][m] for m in runs[tag][d]["evidence"]),                 f"draw {d} {tag} does not match notebook 05"
        z = averaged_logits(models, q)
        queries = {}
        for key, sub in q.groupby("molecule_id"):
            queries[key] = [clean(m, i, p) for m, i, p, mode, add in zip(
                sub["ms2_mzs"], sub["ms2_normalized_intensities"], sub["precursor_mz"], sub["ionization_mode"], sub["adduct"])
                if spectra_store.polarity(mode, add) > 0]
            queries[key] = [c for c in queries[key] if len(c[0])]
        for tag in tags:
            run = runs[tag][d]
            prep = class2eval.prepare_molecules(run["evidence"], run["lib"], pool, index[tag], excl[tag], z, fp_packed)
            for (truth, ev), mol in zip(run["evidence"].items(), prep):
                if mol is None:
                    rows += [{"molecule": truth, "draw": d, "cond": tag, "u": u, "rr": 0.0} for u in (0.0, *U_GRID, *U_EXPLORATORY)]
                    continue
                cand = channel2._candidates(ev, pool, excl[tag], dict(run["lib"].get(truth, [])))
                term, covered = isdb_term(pool.inchikey14[cand], queries.get(truth, []), store, row_of)
                coverage.append({"cond": tag, "truth_covered": bool(covered[mol.truth_position]),
                                 "cand_covered": float(covered.mean()), "has_pos_query": bool(queries.get(truth))})
                for u in (0.0, *U_GRID, *U_EXPLORATORY):
                    rows.append({"molecule": truth, "draw": d, "cond": tag, "u": u, "rr": rr_with_term(mol, params, term, u)})
        print(f"[{time.time() - t0:5.0f}s] draw {d} done", flush=True)

    table = pd.DataFrame(rows)
    cov = pd.DataFrame(coverage)
    print("coverage (molecules with a candidate list):")
    print(cov.groupby("cond")[["truth_covered", "cand_covered", "has_pos_query"]].mean().round(3).to_string())
    per_mol = table.groupby(["cond", "u", "molecule"])["rr"].mean()
    base = per_mol.xs(0.0, level="u")
    out = []
    for u in (*U_GRID, *U_EXPLORATORY):
        delta = (per_mol.xs(u, level="u") - base).unstack("cond")
        parts = [(tag, delta[tag]) for tag in tags]
        if args.cohort == "A":
            parts.append(("mixed", (1 - P_CLASS1) * delta["A2"] + P_CLASS1 * delta["A1"]))
        for label, series in parts:
            series = series.dropna()
            low, high = evaluate.paired_bootstrap_ci(series.to_numpy(), random_state=config.RANDOM_STATE)
            out.append({"u": u, "exploratory": u in U_EXPLORATORY, "condition": label, "n": len(series), "delta": series.mean(), "ci_low": low, "ci_high": high})
    result = pd.DataFrame(out)
    print("base RR@25: " + " | ".join(f"{tag} {base.xs(tag, level='cond').mean():.4f}" for tag in tags))
    print(result.round(4).to_string(index=False))
    if not args.limit:
        dest = config.DATA_PROCESSED_DIR / "bench"
        dest.mkdir(parents=True, exist_ok=True)
        suffix = "" if args.cohort == "A" else "_report_b"
        table.to_parquet(dest / f"isdb_library{suffix}_rows.parquet", index=False)
        result.to_csv(dest / f"isdb_library{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
