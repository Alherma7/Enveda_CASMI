"""ISDB as a simulated spectral library on report A (decision log section 5, item 4; pre-registered 2026-10-02).

Each candidate with an ISDB v5 CFM-ID spectrum ([M+H]+, energySum) gets the max entropy similarity of the
molecule's positive query spectra against it, centred on the mean of the window's covered candidates (uncovered
= 0, so being in LOTUS adds nothing). The shipped score (R1+R2, v = 4) plus u x term is compared, per molecule
and paired, with the shipped score alone, on notebook 05's report-A draws (A2 Class-2, A1 Class-1 conditions).

    python scripts/isdb_library_report_a.py [--cohort A|B] [--limit N]

--cohort B: report B (notebook 05's B2 draws, Class-2 condition only), the confirmation run.

    python scripts/isdb_library_report_a.py --arm neg|wiki|wiki_neg [--cohort A|B] [--limit N]
    python scripts/isdb_library_report_a.py --coverage-keys keys.txt [--cohort A|B]

--arm (docs/research/2026-10-02-isdb-coverage.md, pre-registered): the libraries of ARMS at u = 8 against the
current state, the positive LOTUS library at u = 8, per molecule and paired. --coverage-keys: truth and candidate
coverage of the positive LOTUS library alone and with the extra inchikey14s of a text file (one per line), no
scoring.

The full MGF is used (evaluation structures included): ISDB is a simulator's output, available the same way for
the hidden test. Parsed spectra are cached in data/processed/isdb/isdb_library.parquet (positive LOTUS) and
data/processed/isdb_ext/ (negative LOTUS, positive LOTUS + Wikidata).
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
from src import channel2, class2eval, config, data, evaluate, fpnet, fpnet_data, isdb, simlib  # noqa: E402
from src import pool as pool_mod  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from compare_fpnet_report_a import DIAG, P_CLASS1, SPEC_COLS, V, averaged_logits  # noqa: E402

MGF = ROOT / "data" / "external" / "isdb" / "isdb_lotus_pos_energySum.mgf"
CACHE = config.DATA_PROCESSED_DIR / "isdb" / "isdb_library.parquet"
SHIPPED = [("models/fpnet/s_ctr_aug/best.pt", "single"), ("models/fpnet/m_ctr_aug/best.pt", "merged")]
U_GRID = (0.5, 1.0, 2.0, 4.0, 8.0)  # pre-registered (decision log section 5, item 4)
U_EXPLORATORY = (16.0, 32.0)  # added after the smoke run showed the term's scale is small; NOT for the decision
EXT = config.DATA_PROCESSED_DIR / "isdb_ext"
NEG_MGF = ROOT / "data" / "external" / "isdb" / "isdb_lotus_neg_energySum.mgf"
NEG_CACHE = EXT / "isdb_library_neg.parquet"
WIKI_MGF = ROOT / "data" / "external" / "isdb" / "isdb_wikidata_pos_energySum.mgf"
WIKI_CACHE = EXT / "isdb_library_pos_wikidata.parquet"  # positive LOTUS rows first, then Wikidata-only structures
ARMS = {"neg": (CACHE, NEG_CACHE), "wiki": (WIKI_CACHE,), "wiki_neg": (WIKI_CACHE, NEG_CACHE)}
U_ARM = 8.0  # the current weight (decision log section 5, item 4); fixed, no grid
SETTINGS = ("u0", "current", "arm")


def load_library() -> simlib.SimLibrary:
    """The full ISDB MGF parsed once into CACHE (the file the submission ships), then loaded as the submission does."""
    if not CACHE.exists():
        frame, skipped = isdb.parse_mgf(MGF)
        frame = frame.drop_duplicates("inchikey14")
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        frame[["inchikey14", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]].to_parquet(CACHE)
        print(f"parsed ISDB: {len(frame):,} structures ({skipped:,} records skipped)", flush=True)
    return simlib.SimLibrary.load(CACHE)


def library_frame(mgf: Path, polarity: float, first: pd.DataFrame | None = None) -> pd.DataFrame:
    """The parsed MGF in the library layout (one row per inchikey14, a constant `polarity` column); `first`'s rows
    win over the MGF's for the structures both hold."""
    frame, skipped = isdb.parse_mgf(mgf)
    print(f"parsed {mgf.name}: {frame['inchikey14'].nunique():,} structures ({skipped:,} records skipped)", flush=True)
    frame = frame[["inchikey14", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]]
    if first is not None:
        frame = pd.concat([first[frame.columns], frame], ignore_index=True)
    return frame.drop_duplicates("inchikey14").assign(polarity=polarity)


def build_arm_library(arm: str):
    """The arm's libraries, parsed into data/processed/isdb_ext/ on first use."""
    EXT.mkdir(parents=True, exist_ok=True)
    if NEG_CACHE in ARMS[arm] and not NEG_CACHE.exists():
        library_frame(NEG_MGF, -1.0).to_parquet(NEG_CACHE)
    if WIKI_CACHE in ARMS[arm] and not WIKI_CACHE.exists():
        library_frame(WIKI_MGF, 1.0, first=pd.read_parquet(CACHE)).to_parquet(WIKI_CACHE)
    return simlib.load(ARMS[arm])


def usable_coverage(library, keys, queries) -> np.ndarray:
    """Candidates in a library whose polarity has queries (the ones the term can move)."""
    if isinstance(library, simlib.MultiLibrary):
        pairs = zip(library.libraries, queries)
    else:
        pairs = [(library, queries)]
    out = np.zeros(len(keys), dtype=bool)
    for lib, q in pairs:
        if q:
            out |= np.fromiter((k in lib.row_of for k in keys), dtype=bool, count=len(keys))
    return out


def cohort_setup(cohort: str, pool):
    if cohort == "A":
        held, libs, tags = fpnet_data.load_cohorts()["report_a"], (class2eval.REPORT_LIB,), ("A2", "A1")
        excl = {"A2": class2eval.pool_exclusions(set(held), pool), "A1": frozenset()}
    else:
        held, libs, tags = fpnet_data.load_cohorts()["report_b"], class2eval.REPORT_B_LIBS, ("B2",)
        excl = {"B2": class2eval.pool_exclusions(set(held), pool)}
    return held, libs, tags, excl


def load_runs(tags, limit=None):
    runs, index = {}, {}
    for tag in tags:
        with open(DIAG / f"runs_{tag}.pkl", "rb") as fh:
            runs[tag], index[tag] = pickle.load(fh)
        if limit:
            for run in runs[tag]:
                run["evidence"] = dict(list(run["evidence"].items())[:limit])
    return runs, index


def coverage_only(keys_path: Path, cohort: str, limit=None):
    """Truth and candidate coverage of the positive LOTUS library alone and with the extra inchikey14s, over the
    molecules whose truth is among the candidates (every draw), without scoring."""
    base = set(pd.read_parquet(CACHE, columns=["inchikey14"])["inchikey14"])
    extended = set(Path(keys_path).read_text().split()) | base
    pool = pool_mod.load_pool()
    _, _, tags, excl = cohort_setup(cohort, pool)
    runs, _ = load_runs(tags, limit)
    out = []
    for tag in tags:
        for d, run in enumerate(runs[tag]):
            for truth, ev in run["evidence"].items():
                keys = pool.inchikey14[channel2._candidates(ev, pool, excl[tag], dict(run["lib"].get(truth, [])))]
                if truth not in set(keys):
                    continue
                in_base = np.fromiter((k in base for k in keys), dtype=bool, count=len(keys))
                in_ext = np.fromiter((k in extended for k in keys), dtype=bool, count=len(keys))
                out.append({"cond": tag, "draw": d, "truth": truth, "truth_base": truth in base,
                            "truth_ext": truth in extended, "cand_base": in_base.mean(), "cand_ext": in_ext.mean()})
    table = pd.DataFrame(out)
    print(f"extra keys: {len(extended - base):,} structures not in the positive LOTUS library")
    cols = ["truth_base", "truth_ext", "cand_base", "cand_ext"]
    print("molecule-draws:\n" + table.groupby("cond")[cols].mean().round(3).to_string())
    distinct = table.drop_duplicates(["cond", "truth"])
    print("distinct truths:\n" + distinct.groupby("cond")[["truth_base", "truth_ext"]].mean().round(3).to_string())


def rr_with_term(mol, params, term, u) -> float:
    """`class2eval.channel2_rr` for one molecule with the shipped formula's ISDB term at weight u."""
    inside = np.flatnonzero(mol.analog_distance <= params.analog_window_da)[: params.n_analog]
    if len(inside):
        analog = (mol.tanimoto[:, inside] * (mol.analog_sims[inside] ** params.sim_power)[None, :]).max(axis=1)
    else:
        analog = np.zeros(len(mol.lib))
    score = channel2.combined_score(mol.lib, analog, dataclasses.replace(params, u=u),
                                    channel2.fp_term_z(mol.fp, mol.mist), term)
    order = np.lexsort((mol.mass_error, -score))
    rank = int(np.flatnonzero(order == mol.truth_position)[0]) + 1
    return 1.0 / rank if rank <= config.TOPN else 0.0


def arm_rows(mol, keys, truth, d, tag, params, library, arm_library, queries, arm_queries, coverage) -> list:
    """RR at u = 0, at the current state (positive LOTUS, u = 8) and with the arm's libraries (u = 8)."""
    if mol is None:
        return [{"molecule": truth, "draw": d, "cond": tag, "setting": s, "rr": 0.0} for s in SETTINGS]
    term, covered = library.term_and_coverage(keys, queries)
    arm_term, arm_covered = arm_library.term_and_coverage(keys, arm_queries)
    t = mol.truth_position
    coverage.append({"cond": tag, "truth_covered": bool(covered[t]), "truth_covered_arm": bool(arm_covered[t]),
                     "truth_usable": bool(covered[t] and queries),
                     "truth_usable_arm": bool(usable_coverage(arm_library, keys, arm_queries)[t]),
                     "cand_covered": float(covered.mean()), "cand_covered_arm": float(arm_covered.mean()),
                     "has_pos_query": bool(queries), "term_changed": not np.array_equal(term, arm_term)})
    return [{"molecule": truth, "draw": d, "cond": tag, "setting": s, "rr": rr_with_term(mol, params, x, u)}
            for s, x, u in (("u0", term, 0.0), ("current", term, U_ARM), ("arm", arm_term, U_ARM))]


def report_arm(table: pd.DataFrame, cov: pd.DataFrame, tags, args):
    print("coverage (molecules with a candidate list):")
    print(cov.groupby("cond").mean(numeric_only=True).round(3).to_string())
    per_mol = table.groupby(["cond", "setting", "molecule"])["rr"].mean()
    out = []
    for label, treat, ref in (("arm - current", "arm", "current"), ("current - u0", "current", "u0")):
        delta = (per_mol.xs(treat, level="setting") - per_mol.xs(ref, level="setting")).unstack("cond")
        parts = [(tag, delta[tag]) for tag in tags]
        if args.cohort == "A":
            parts.append(("mixed", (1 - P_CLASS1) * delta["A2"] + P_CLASS1 * delta["A1"]))
        for cond, series in parts:
            series = series.dropna()
            low, high = evaluate.paired_bootstrap_ci(series.to_numpy(), random_state=config.RANDOM_STATE)
            out.append({"arm": args.arm, "comparison": label, "condition": cond, "n": len(series),
                        "delta": series.mean(), "ci_low": low, "ci_high": high})
    result = pd.DataFrame(out)
    means = per_mol.groupby(level=["cond", "setting"]).mean()
    print("RR@25: " + " | ".join(f"{tag} {s} {means[(tag, s)]:.4f}" for tag in tags for s in SETTINGS))
    print(result.round(4).to_string(index=False))
    if not args.limit:
        dest = config.DATA_PROCESSED_DIR / "bench"
        dest.mkdir(parents=True, exist_ok=True)
        suffix = f"_{args.arm}" + ("" if args.cohort == "A" else "_report_b")
        table.to_parquet(dest / f"isdb_coverage{suffix}_rows.parquet", index=False)
        result.to_csv(dest / f"isdb_coverage{suffix}.csv", index=False)
        cov.to_csv(dest / f"isdb_coverage{suffix}_cov.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="molecules per draw (smoke test only)")
    parser.add_argument("--cohort", choices=("A", "B"), default="A")
    parser.add_argument("--arm", choices=tuple(ARMS), default=None)
    parser.add_argument("--coverage-keys", type=Path, default=None)
    args = parser.parse_args()
    if args.coverage_keys is not None:
        return coverage_only(args.coverage_keys, args.cohort, args.limit)

    library = load_library()
    arm_library = None if args.arm is None else build_arm_library(args.arm)
    pool = pool_mod.load_pool()
    fp_packed = pool_mod.load_fpnet_fingerprints(name="fp_fpnet.npy")
    models = [(fpnet.load_checkpoint(ROOT / ck, "cpu")[0], view) for ck, view in SHIPPED]
    held, libs, tags, excl = cohort_setup(args.cohort, pool)
    runs, index = load_runs(tags, args.limit)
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
        queries, arm_queries = {}, {}
        for key, sub in q.groupby("molecule_id"):
            queries[key] = simlib.query_spectra(sub)
            if arm_library is not None:
                arm_queries[key] = arm_library.queries(sub)
        for tag in tags:
            run = runs[tag][d]
            prep = class2eval.prepare_molecules(run["evidence"], run["lib"], pool, index[tag], excl[tag], z, fp_packed)
            for (truth, ev), mol in zip(run["evidence"].items(), prep):
                if arm_library is not None:
                    keys = pool.inchikey14[channel2._candidates(ev, pool, excl[tag], dict(run["lib"].get(truth, [])))]
                    rows += arm_rows(mol, keys, truth, d, tag, params, library, arm_library, queries.get(truth, []),
                                     arm_queries.get(truth, arm_library.queries(q.iloc[:0])), coverage)
                    continue
                if mol is None:
                    rows += [{"molecule": truth, "draw": d, "cond": tag, "u": u, "rr": 0.0} for u in (0.0, *U_GRID, *U_EXPLORATORY)]
                    continue
                cand = channel2._candidates(ev, pool, excl[tag], dict(run["lib"].get(truth, [])))
                term, covered = library.term_and_coverage(pool.inchikey14[cand], queries.get(truth, []))
                coverage.append({"cond": tag, "truth_covered": bool(covered[mol.truth_position]),
                                 "cand_covered": float(covered.mean()), "has_pos_query": bool(queries.get(truth))})
                for u in (0.0, *U_GRID, *U_EXPLORATORY):
                    rows.append({"molecule": truth, "draw": d, "cond": tag, "u": u, "rr": rr_with_term(mol, params, term, u)})
        print(f"[{time.time() - t0:5.0f}s] draw {d} done", flush=True)

    if arm_library is not None:
        return report_arm(pd.DataFrame(rows), pd.DataFrame(coverage), tags, args)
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
