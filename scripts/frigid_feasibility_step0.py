"""FRIGID inside the submission, step 0 (docs/research/2026-10-22-frigid-submission-feasibility-sheet.md).

CPU only, no GPU. Report A in the Class 2 regime (library hits removed), candidate rows from
data/processed/ranker_gfi/parts/report_a_000.parquet with the out-of-fold ranker score of
results_with_ra_notims_0.615 (same rows, same order; checked here).

P0a  formula: with the truth and its close neighbours (Morgan Tanimoto >= T) removed, is the truth formula the one
     of the best remaining candidate (i) or among its 3 first distinct formulas (ii)? On all groups and on the
     lowest-score quarter the selector would pick.
P0b  [M+H]+ coverage in enveda-np-examples (reads 3 columns of train.parquet, filtered).
P0c  selector: share of wrong top-1 among the lowest-score groups (17 % and 25 %).
P0d  insertion: rules on the 30 molecules of the 2026-10-21 run, and the cost of a wrong insertion at rank 1 / 2.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluate import canonicalize_to_inchikey14  # noqa: E402

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]
PARTS = ROOT / "data/processed/ranker_gfi/parts/report_a_000.parquet"
OOF = ROOT / "data/processed/ranker_gfi/results_with_ra_notims_0.615/oof_rows_report_a.parquet"
POOL = ROOT / "data/processed/pool/pool.parquet"
COHORT = ROOT / "kaggle/frigid_np_dataset/data/cohort.csv"
RUN = ROOT / "data/external/frigid_np_run_out"
TRAIN = ROOT / "data/raw/train.parquet"
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def load_rows() -> pd.DataFrame:
    p = pd.read_parquet(PARTS, columns=["group", "molecule", "draw", "candidate", "label", "fp_raw", "mass_error_ppm"])
    o = pd.read_parquet(OOF, columns=["regime", "molecule", "label", "fp_raw", "mass_error_ppm", "score"])
    o = o[o.regime == "class2_report_a"].reset_index(drop=True)
    assert len(p) == len(o) and np.array_equal(p.molecule.values, o.molecule.values)
    assert np.array_equal(p.label.values, o.label.values)
    assert np.allclose(p.fp_raw.values, o.fp_raw.values, equal_nan=True)
    assert np.allclose(p.mass_error_ppm.values, o.mass_error_ppm.values, equal_nan=True)
    p["score"] = o.score.values
    assert (p.groupby("group").label.sum() == 1).all()
    return p


def structure_table(keys: set[str]) -> pd.DataFrame:
    pool = pd.read_parquet(POOL, columns=["inchikey14", "smiles"]).drop_duplicates("inchikey14")
    pool = pool[pool.inchikey14.isin(keys)]
    missing = keys - set(pool.inchikey14)
    assert not missing, f"{len(missing)} keys not in the pool"
    formulas, fps = [], []
    for smi in pool.smiles:
        mol = Chem.MolFromSmiles(smi)
        formulas.append(rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None)
        fps.append(_MORGAN.GetFingerprint(mol) if mol is not None else None)
    return pd.DataFrame({"formula": formulas, "fp": fps}, index=pool.inchikey14.values)


def per_group(rows: pd.DataFrame, st: pd.DataFrame, thresholds: list[float]) -> pd.DataFrame:
    out = []
    for g, d in rows.groupby("group", sort=False):
        d = d.sort_values("score", ascending=False, kind="stable")
        truth = d.molecule.iat[0]
        t_formula, t_fp = st.at[truth, "formula"], st.at[truth, "fp"]
        rec = {"group": g, "molecule": truth, "draw": d.draw.iat[0], "top_score": d.score.iat[0],
               "top1_ok": int(d.label.iat[0] == 1), "n": len(d)}
        others = d[d.label == 0]
        sims = np.array(DataStructs.BulkTanimotoSimilarity(t_fp, [st.at[c, "fp"] for c in others.candidate])) \
            if len(others) else np.array([])
        for t in thresholds:
            red = others[sims < t] if len(others) else others
            forms = [st.at[c, "formula"] for c in red.candidate]
            first3 = list(dict.fromkeys(forms))[:3]
            rec[f"left_{t}"] = len(red)
            rec[f"red_top_{t}"] = red.score.iat[0] if len(red) else -np.inf
            rec[f"f1_{t}"] = int(bool(forms) and forms[0] == t_formula)
            rec[f"f3_{t}"] = int(t_formula in first3)
        out.append(rec)
    return pd.DataFrame(out)


def boot(df: pd.DataFrame, col: str, reps: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of col with a bootstrap interval resampling molecules (their 5 draws stay together)."""
    by = df.groupby("molecule")[col].agg(["sum", "count"])
    s, c = by["sum"].values, by["count"].values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(by), size=(reps, len(by)))
    means = s[idx].sum(1) / c[idx].sum(1)
    return s.sum() / c.sum(), *np.percentile(means, [2.5, 97.5])


def fmt(x: tuple[float, float, float]) -> str:
    return f"{100 * x[0]:.1f} % [{100 * x[1]:.1f}, {100 * x[2]:.1f}]"


def p0b() -> dict:
    t = ds.dataset(TRAIN).to_table(columns=["inchikey14", "adduct", "ionization_mode"],
                                   filter=ds.field("ingest_lib") == "enveda-np-examples").to_pandas()
    by = t.groupby("inchikey14")
    mh = by.adduct.apply(lambda a: (a == "[M+H]+").any())
    neg_only = by.ionization_mode.apply(lambda m: set(m.str.lower()) <= {"negative"})
    return {"molecules": int(len(mh)), "with_mh": float(mh.mean()), "negative_only": float(neg_only.mean()),
            "modes": t.ionization_mode.value_counts().to_dict()}


def rr(keys: list[str], truth: str) -> float:
    for i, k in enumerate(keys[:25]):
        if k == truth:
            return 1.0 / (i + 1)
    return 0.0


def insert(ours: list[str], new: str | None, pos: int) -> list[str]:
    if new is None or new in ours[:pos]:
        return ours
    rest = [k for k in ours if k != new]
    return (rest[:pos] + [new] + rest[pos:])[:25]


def p0d(rows: pd.DataFrame, cut: float) -> dict:
    cohort = pd.read_csv(COHORT)
    frigid = {}
    for grp in ("unseen", "control"):
        pr = pd.read_csv(RUN / f"frigid_out_{grp}" / "predictions.csv")
        cols = [c for c in pr.columns if c.startswith("pred_smiles_")]
        for _, r in pr.iterrows():
            keys = [canonicalize_to_inchikey14(s) for s in r[cols] if isinstance(s, str)]
            frigid[r["name"]] = list(dict.fromkeys(k for k in keys if k))
    res = []
    for _, c in cohort.iterrows():
        d_all = rows[rows.molecule == c.inchikey14]
        top_f = frigid.get(c.spec, [None])[0] if frigid.get(c.spec) else None
        for g, d in d_all.groupby("group"):
            ours = d.sort_values("score", ascending=False, kind="stable").candidate.tolist()[:25]
            low = d.score.max() <= cut
            res.append({"spec": c.spec, "grp": c.group, "group": g, "low": low, "base": rr(ours, c.inchikey14),
                        "rank1": rr(insert(ours, top_f, 0), c.inchikey14),
                        "rank2": rr(insert(ours, top_f, 1), c.inchikey14),
                        "gated": rr(insert(ours, top_f, 0 if low else 1), c.inchikey14)})
    r = pd.DataFrame(res)
    found = r.groupby("grp").spec.nunique().to_dict()
    summary = r.groupby("grp")[["base", "rank1", "rank2", "gated"]].mean().round(4).to_dict("index")
    # cost of a WRONG insertion on the groups the selector picks (truth is in our list here)
    sel = []
    for g, d in rows.groupby("group", sort=False):
        if d.score.max() > cut:
            continue
        ours = d.sort_values("score", ascending=False, kind="stable").candidate.tolist()[:25]
        truth = d.molecule.iat[0]
        sel.append((rr(ours, truth), rr(insert(ours, "WRONG", 0), truth), rr(insert(ours, "WRONG", 1), truth)))
    sel = np.array(sel)
    return {"molecules_found_in_report_a": found, "rr_by_rule": summary, "selected_groups": len(sel),
            "wrong_insert_cost_rank1": float(sel[:, 1].mean() - sel[:, 0].mean()),
            "wrong_insert_cost_rank2": float(sel[:, 2].mean() - sel[:, 0].mean()),
            "selected_base_rr": float(sel[:, 0].mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data/processed/frigid_feasibility/step0.json")
    ap.add_argument("--skip-p0b", action="store_true")
    args = ap.parse_args()
    thresholds = [0.6, 0.7, 0.8, 1.01]  # 1.01 = remove only the truth (reviewer's check)

    rows = load_rows()
    st = structure_table(set(rows.candidate) | set(rows.molecule))
    pg = per_group(rows, st, thresholds)
    print(f"groups {len(pg)}, molecules {pg.molecule.nunique()}, candidates {len(rows)}")
    rep: dict = {"groups": len(pg), "molecules": int(pg.molecule.nunique())}

    # P0c: selector on the full list (what we see when the truth is reachable)
    rep["P0c"] = {}
    for q in (0.17, 0.25):
        cut = pg.top_score.quantile(q)
        sel = pg[pg.top_score <= cut].copy()
        sel["wrong"] = 1 - sel.top1_ok
        rep["P0c"][q] = {"cut": float(cut), "n": len(sel), "s_wrong_top1": fmt(boot(sel, "wrong"))}
        print(f"P0c lowest {q:.0%}: s (top-1 wrong) = {fmt(boot(sel, 'wrong'))}  (all groups: "
              f"{100 * (1 - pg.top1_ok.mean()):.1f} %)")

    # P0a: formula with truth (+ neighbours) removed; on all groups and on the selector's quarter of the
    # reduced list (what a Class 3 molecule looks like to the selector)
    rep["P0a"] = {}
    for t in thresholds:
        cut = pg[f"red_top_{t}"].replace(-np.inf, np.nan).quantile(0.25)
        sel = pg[pg[f"red_top_{t}"] <= cut]
        rep["P0a"][t] = {"all_f1": fmt(boot(pg, f"f1_{t}")), "all_f3": fmt(boot(pg, f"f3_{t}")),
                         "sel_f1": fmt(boot(sel, f"f1_{t}")), "sel_f3": fmt(boot(sel, f"f3_{t}")),
                         "sel_n": len(sel), "empty_share": float((pg[f"left_{t}"] == 0).mean())}
        print(f"P0a T={t}: all (i) {rep['P0a'][t]['all_f1']} (ii) {rep['P0a'][t]['all_f3']} | selector quarter "
              f"(i) {rep['P0a'][t]['sel_f1']} (ii) {rep['P0a'][t]['sel_f3']} | empty lists "
              f"{100 * rep['P0a'][t]['empty_share']:.1f} %")

    if not args.skip_p0b:
        rep["P0b"] = p0b()
        print(f"P0b np-examples: {rep['P0b']['molecules']} molecules, with [M+H]+ "
              f"{100 * rep['P0b']['with_mh']:.1f} %, negative only {100 * rep['P0b']['negative_only']:.1f} %")

    rep["P0d"] = p0d(rows, float(pg.top_score.quantile(0.25)))
    print("P0d", json.dumps(rep["P0d"], indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pg.to_parquet(args.out.with_name("step0_groups.parquet"))
    args.out.write_text(json.dumps(rep, indent=1, default=str))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
