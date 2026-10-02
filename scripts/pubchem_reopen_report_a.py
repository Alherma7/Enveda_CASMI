"""Cost side + net effect of the PubChemLite reopen on report A (docs/research/2026-10-02-pubchem-reopen.md,
pre-registered). Notebook 05's report-A draws (A2 Class-2, A1 Class-1), shipped FPNet R1+R2 at v = 4; per molecule,
RR@25 with the pool extended by `scripts/pubchem_reopen_build.py`'s structures minus RR@25 with today's pool, under
(a) the shipped formula (u = 0) and (b) shipped + ISDB u = 8. The net effect combines that cost with the benefit
shares of `scripts/pubchem_reopen_benefit.py` (`pubchemlite.net_per_molecule`).

    python scripts/pubchem_reopen_report_a.py [--limit N]
Writes data/processed/pubchem_reopen/{report_a_rows.parquet, report_a_result.csv}.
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
from src import channel2, class2eval, config, data, evaluate, fpnet, fpnet_data, pubchemlite, simlib  # noqa: E402
from src import pool as pool_mod  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from compare_fpnet_report_a import DIAG, P_CLASS1, SPEC_COLS, V, averaged_logits  # noqa: E402
from isdb_library_report_a import CACHE as ISDB_LIBRARY, SHIPPED, rr_with_term  # noqa: E402

OUT_DIR = config.DATA_PROCESSED_DIR / "pubchem_reopen"
U_ISDB = 8.0
PPM = 8.5
CONDITIONS = {"a": 0.0, "b": U_ISDB}
PRIMARY = "primary"


def extended_pool(pool):
    frame = pd.read_parquet(OUT_DIR / "extra_pool.parquet")
    ext = pubchemlite.append_rows(pool, frame, np.load(OUT_DIR / "extra_morgan.npy"))
    fp = np.concatenate([np.asarray(pool_mod.load_fpnet_fingerprints()), np.load(OUT_DIR / "extra_fpnet.npy")])
    return ext, fp


def ci_row(label, series):
    series = series.dropna()
    low, high = evaluate.paired_bootstrap_ci(series.to_numpy(), random_state=config.RANDOM_STATE)
    return {"comparison": label, "n": len(series), "mean": series.mean(), "ci_low": low, "ci_high": high}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="molecules per draw (smoke test only)")
    args = parser.parse_args()

    library = simlib.SimLibrary.load(ISDB_LIBRARY)
    pool = pool_mod.load_pool()
    n_base = len(pool.inchikey14)
    fp_base = pool_mod.load_fpnet_fingerprints()
    ext, fp_ext = extended_pool(pool)
    pcl_keys = set(pubchemlite.read_pubchemlite(ROOT / "data/external/pubchem/PubChemLite_exposomics_20260925.csv")["inchikey14"])
    models = [(fpnet.load_checkpoint(ROOT / ck, "cpu")[0], view) for ck, view in SHIPPED]
    held = fpnet_data.load_cohorts()["report_a"]
    excl = {"A2": class2eval.pool_exclusions(set(held), pool), "A1": frozenset()}
    runs, index = {}, {}
    for tag in ("A2", "A1"):
        with open(DIAG / f"runs_{tag}.pkl", "rb") as fh:
            runs[tag], index[tag] = pickle.load(fh)
        if args.limit:
            for run in runs[tag]:
                run["evidence"] = dict(list(run["evidence"].items())[:args.limit])
    meta = data.load_metadata(config.TRAIN_PARQUET)
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
    query_pool = meta.index[meta["inchikey14"].isin(set(held)) & meta["ingest_lib"].isin((class2eval.REPORT_LIB,))]
    params = dataclasses.replace(channel2.SHIPPED_PARAMS, v=V)

    rows, t0 = [], time.time()
    for d in range(len(runs["A2"])):
        q = data.load_rows_by_position(config.TRAIN_PARQUET, class2eval.sample_query_rows(meta, query_pool, counts, seed=d),
                                       columns=SPEC_COLS)
        q["molecule_id"] = q["inchikey14"]
        n_spec = q.groupby("molecule_id").size().to_dict()
        for tag in ("A2", "A1"):
            assert all(n_spec[m] == runs[tag][d]["n_spectra"][m] for m in runs[tag][d]["evidence"]), \
                f"draw {d} {tag} does not match notebook 05"
        z = averaged_logits(models, q)
        queries = {key: simlib.query_spectra(sub) for key, sub in q.groupby("molecule_id")}
        for tag in ("A2", "A1"):
            run = runs[tag][d]
            ev_ext = {k: pubchemlite.extend_evidence(ev, ext, n_base, PPM) for k, ev in run["evidence"].items()}
            for pool_name, P, fp, evidence in (("base", pool, fp_base, run["evidence"]), ("ext", ext, fp_ext, ev_ext)):
                prep = class2eval.prepare_molecules(evidence, run["lib"], P, index[tag], excl[tag], z, fp)
                for (truth, ev), mol in zip(evidence.items(), prep):
                    common = {"molecule": truth, "draw": d, "cond": tag, "pool": pool_name}
                    if mol is None:
                        rows += [{**common, "u": u, "rr": 0.0, "n_cand": 0} for u in CONDITIONS.values()]
                        continue
                    cand = channel2._candidates(ev, P, excl[tag], dict(run["lib"].get(truth, [])))
                    term = library.term(P.inchikey14[cand], queries.get(truth, []))
                    n_new = int((cand >= n_base).sum())
                    for u in CONDITIONS.values():
                        rows.append({**common, "u": u, "rr": rr_with_term(mol, params, term, u), "n_cand": len(cand),
                                     "n_new": n_new})
        print(f"[{time.time() - t0:5.0f}s] draw {d} done", flush=True)

    table = pd.DataFrame(rows)
    per_mol = table.groupby(["cond", "u", "pool", "molecule"])["rr"].mean()
    benefit = pd.read_csv(OUT_DIR / "benefit.csv")
    out = []
    for name, u in CONDITIONS.items():
        delta = (per_mol.xs((u, "ext"), level=("u", "pool")) - per_mol.xs((u, "base"), level=("u", "pool"))).unstack("cond")
        ext_a2 = per_mol.xs(("A2", u, "ext"), level=("cond", "u", "pool"))
        if u:
            rr_rec = ext_a2[[k not in library.row_of for k in ext_a2.index]].mean()
        else:
            rr_rec = ext_a2.mean()
        rr_rec_pcl = ext_a2[[k in pcl_keys for k in ext_a2.index]].mean()
        base_a2 = per_mol.xs(("A2", u, "base"), level=("cond", "u", "pool")).mean()
        print(f"({name}) u={u}: base A2 {base_a2:.4f}, ext A2 {ext_a2.mean():.4f}; RR_rec {rr_rec:.4f} "
              f"(sensitivity, truths in PubChemLite: {rr_rec_pcl:.4f}, n={sum(k in pcl_keys for k in ext_a2.index)})")
        out += [{**ci_row(f"({name}) A2 ext - base", delta["A2"]), "u": u},
                {**ci_row(f"({name}) A1 ext - base", delta["A1"]), "u": u},
                {**ci_row(f"({name}) mixed ext - base", (1 - P_CLASS1) * delta["A2"] + P_CLASS1 * delta["A1"]), "u": u}]
        for _, b in benefit.iterrows():
            net = pd.Series(pubchemlite.net_per_molecule(delta["A2"], delta["A1"], b["s2_out_coconut_in_pcl"],
                                                         b["t2_out_both"], rr_rec, P_CLASS1), index=delta.index)
            label = f"({name}) NET [{b['population'][:40]}] s2={b['s2_out_coconut_in_pcl']:.3f} t2={b['t2_out_both']:.3f} RR_rec={rr_rec:.3f}"
            row = {**ci_row(label, net), "u": u, "primary": b["population"].startswith(PRIMARY)}
            if row["primary"]:
                row["go"] = bool(row["mean"] >= 0.01 and row["ci_low"] > 0)
            out.append(row)
    ref = (per_mol.xs((U_ISDB, "ext"), level=("u", "pool")) - per_mol.xs((0.0, "base"), level=("u", "pool"))).unstack("cond")
    out.append({**ci_row("(ref) mixed ext+ISDB - base shipped", (1 - P_CLASS1) * ref["A2"] + P_CLASS1 * ref["A1"]), "u": U_ISDB})
    result = pd.DataFrame(out)
    n_cand = table[table["n_cand"] > 0].groupby("pool")["n_cand"].median()
    print(f"median candidates per molecule: {n_cand.to_dict()}; median new per molecule (ext): "
          f"{table.loc[(table['pool'] == 'ext') & (table['n_cand'] > 0), 'n_new'].median()}")
    with pd.option_context("display.width", 250, "display.max_colwidth", 120):
        print(result.round(4).to_string(index=False))
    if not args.limit:
        table.to_parquet(OUT_DIR / "report_a_rows.parquet", index=False)
        result.to_csv(OUT_DIR / "report_a_result.csv", index=False)


if __name__ == "__main__":
    main()
