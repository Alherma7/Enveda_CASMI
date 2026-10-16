"""Electron-mass sheet, step 1 (docs/research/2026-10-16-electron-mass-sheet.md). Of all ranker tables, only report A
queries come from an Enveda library (enveda-np-examples); every other cohort queries public libraries. The hidden test
had 0.000548 Da subtracted from positive-mode m/z; report A did not.

`build`: re-derives each report-A draw exactly as scripts/build_ranker_dataset.py did (same rows, same seeds),
checks that the unshifted recomputation reproduces the stored target_mass / mass_error_da, and writes
data/processed/ranker_gfi_em and ranker_gfi_c1_em: symlinks to the original tables, except report_a.parquet with
target_mass, mass_error_da and mass_error_ppm recomputed from shifted precursors (test-like).

`score`: arm H = the control run's fold models (trained on unshifted data) on the shifted report A rows; arm F = the
run trained on the _em tables (report A shifted inside the folds), read out-of-fold. Prints the sheet's reading.

    python scripts/electron_mass_step1.py build
    python scripts/train_ranker_gatefree.py --with-report-a --isdb-control --c1-share 0.615 --data-c1t <empty> \
        --tag _em_ctrl --no-save --save-folds                                                    # control C
    python scripts/train_ranker_gatefree.py --with-report-a --isdb-control --c1-share 0.615 --data-c1t <empty> \
        --data data/processed/ranker_gfi_em --data-c1 data/processed/ranker_gfi_c1_em --tag _em_fix --no-save  # F
    python scripts/electron_mass_step1.py score
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import class2eval, config, data, features, ranker, ranker_eval  # noqa: E402
from src import pool as pool_mod  # noqa: E402
from isdb_ranker_posthoc import aligned  # noqa: E402
from ranker_notims_compare import reference_rr  # noqa: E402

SHIFT = 0.000548
DRAWS = 5
BASE, BASE_C1 = config.DATA_PROCESSED_DIR / "ranker_gfi", config.DATA_PROCESSED_DIR / "ranker_gfi_c1"
EM, EM_C1 = config.DATA_PROCESSED_DIR / "ranker_gfi_em", config.DATA_PROCESSED_DIR / "ranker_gfi_c1_em"
CTRL, FIX = BASE / "results_em_ctrl", EM / "results_em_fix"
PASS, NO_HARM = 0.005, -0.005


def draw_targets() -> pd.DataFrame:
    """(molecule, draw) -> target mass unshifted and shifted, plus the share of positive-mode spectra."""
    meta = data.load_metadata(config.TRAIN_PARQUET)
    meta["ionization_mode"] = pd.read_parquet(config.TRAIN_PARQUET, columns=["ionization_mode"])["ionization_mode"]
    keys = class2eval.report_cohort(meta)  # all 250, as built: the draw RNG runs over every molecule of the pool
    query_pool = meta.index[meta["inchikey14"].isin(keys) & meta["ingest_lib"].isin((class2eval.REPORT_LIB,))]
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
    out = []
    for d in range(DRAWS):
        rows = meta.loc[class2eval.sample_query_rows(meta, query_pool, counts, seed=d)]
        positive = (rows["ionization_mode"] == "positive").to_numpy()
        mz = rows["precursor_mz"].to_numpy()
        rows = rows.assign(m0=features.neutral_mass(mz, rows["adduct"].to_numpy()),
                           m1=features.neutral_mass(mz - SHIFT * positive, rows["adduct"].to_numpy()), pos=positive)
        agg = rows.groupby("inchikey14").agg(t0=("m0", "median"), t1=("m1", "median"), pos=("pos", "mean"))
        out.append(agg.reset_index().rename(columns={"inchikey14": "molecule"}).assign(draw=d))
    return pd.concat(out, ignore_index=True)


def shifted(table: pd.DataFrame, targets: pd.DataFrame, pool) -> pd.DataFrame:
    t = table.merge(targets, on=["molecule", "draw"], how="left", validate="many_to_one")
    assert t["t0"].notna().all(), "a report-A group has no re-derived draw"
    cand_mass = t["candidate"].map(pool).to_numpy(np.float64)
    assert not np.isnan(cand_mass).any(), "candidate missing from pool.parquet"
    # the re-derivation must reproduce what was stored (same rows, same seeds)
    # (target_mass is stored as float32: ~1e-5 Da resolution at 300 Da)
    assert np.allclose(t["t0"], t["target_mass"], atol=5e-5), "target_mass not reproduced"
    assert np.allclose(np.abs(cand_mass - t["t0"]), t["mass_error_da"], atol=5e-6), "mass_error_da not reproduced"
    out = table.copy()
    out["target_mass"] = t["t1"].to_numpy(np.float32)
    out["mass_error_da"] = np.abs(cand_mass - t["t1"].to_numpy())
    out["mass_error_ppm"] = (out["mass_error_da"] / t["t1"].to_numpy() * 1e6).astype(np.float32)
    return out


def build() -> None:
    targets = draw_targets()
    print(f"draws re-derived: {len(targets):,}; positive-mode share of spectra {targets['pos'].mean():.1%}; "
          f"median target shift {(targets['t1'] - targets['t0']).median():+.6f} Da")
    pool = pd.read_parquet(pool_mod.POOL_DIR / "pool.parquet", columns=["inchikey14", "neutral_mass"])
    pool = pool.set_index("inchikey14")["neutral_mass"]
    for src, dst in ((BASE, EM), (BASE_C1, EM_C1)):
        dst.mkdir(exist_ok=True)
        for f in src.glob("*.parquet"):
            link = dst / f.name
            if f.name != "report_a.parquet" and not link.exists():
                link.symlink_to(f.resolve())
        table = pd.read_parquet(src / "report_a.parquet")
        new = shifted(table, targets, pool)
        new.to_parquet(dst / "report_a.parquet", index=False)
        truth = new["label"] > 0
        print(f"{dst.name}: {len(new):,} rows; truth |error| ppm median {table.loc[truth, 'mass_error_ppm'].median():.2f}"
              f" -> {new.loc[truth, 'mass_error_ppm'].median():.2f}")


def arm_h(regime_table: pd.DataFrame, folds: dict, models: dict) -> pd.DataFrame:
    """Control fold models on shifted rows: each molecule scored by the models of the fold that held it out."""
    frame = regime_table.copy()
    fold = frame["molecule"].map(folds).to_numpy()
    frame["score"] = 0.0
    for k, ms in models.items():
        te = fold == k
        if te.any():
            frame.loc[te, "score"] = np.mean([ranker.predict(m, frame[te]) for m in ms], axis=0)
    return frame


def score() -> None:
    folds = json.loads((CTRL / "folds.json").read_text())
    models = {}
    for path in sorted((CTRL / "fold_models").glob("fold*_s*.txt")):
        k = int(path.stem.split("_")[0][4:])
        models.setdefault(k, []).append(ranker.load(path))
    ctrl_rows = pd.read_parquet(CTRL / "oof_rows_report_a.parquet")
    fix_rows = pd.read_parquet(FIX / "oof_rows_report_a.parquet")
    rows = []
    for label, regime, base_dir, em_dir in (("A2 (class 2)", "class2_report_a", BASE, EM),
                                            ("A1 (class 1)", "class1_report_a", BASE_C1, EM_C1)):
        # saved OOF rows keep the table's row order (group ids re-factorized); `aligned` checks it and adds isdb_sim
        orig, em = pd.read_parquet(base_dir / "report_a.parquet"), pd.read_parquet(em_dir / "report_a.parquet")
        c = aligned(ctrl_rows[ctrl_rows["regime"] == regime].reset_index(drop=True), orig, f"{label} control")
        f = aligned(fix_rows[fix_rows["regime"] == regime].reset_index(drop=True), em, f"{label} fix")
        h = arm_h(em.reset_index(drop=True), folds, models)
        rr_c, rr_h, rr_f = reference_rr(c), reference_rr(h), reference_rr(f)
        for name, a, b in (("H - C (harm of the test shift today)", rr_h, rr_c),
                           ("F - H (fix vs today, both test-like)", rr_f, rr_h)):
            common = a.index.intersection(b.index)
            rows.append({"slice": label, "comparison": name, **ranker_eval.paired_delta(a.loc[common], b.loc[common]),
                         "base": float(b.loc[common].mean())})
    table_b = pd.read_parquet(BASE / "report_b.parquet")
    per = [reference_rr(aligned(r[r["regime"] == "class2"], table_b, f"B2 {name}"))
           for name, r in (("fix", pd.read_parquet(FIX / "oof_rows_report_b.parquet")),
                           ("control", pd.read_parquet(CTRL / "oof_rows_report_b.parquet")))]
    common = per[0].index.intersection(per[1].index)
    rows.append({"slice": "B2 (report B)", "comparison": "F - C (report B is unshifted)",
                 **ranker_eval.paired_delta(per[0].loc[common], per[1].loc[common]), "base": float(per[1].loc[common].mean())})
    out = pd.DataFrame(rows)
    out.to_csv(config.DATA_PROCESSED_DIR / "electron_mass" / "step1.csv", index=False)
    print(out.round(4).to_string(index=False))
    fh = out[out["comparison"].str.startswith("F - H")].set_index("slice")
    fb = out[out["slice"] == "B2 (report B)"].iloc[0]
    a2_ok = fh.loc["A2 (class 2)", "mean"] >= PASS and fh.loc["A2 (class 2)", "ci_low"] > 0
    a1_ok = fh.loc["A1 (class 1)", "mean"] >= NO_HARM
    b_ok = fb["mean"] >= NO_HARM
    print(f"\nreading: A2 fix >= +{PASS} CI>0: {a2_ok}; A1 >= {NO_HARM}: {a1_ok}; B2 no harm: {b_ok} -> "
          f"{'ADOPT candidate (LB check next)' if a2_ok and a1_ok and b_ok else 'not adopted'}")


if __name__ == "__main__":
    {"build": build, "score": score}[sys.argv[1]]()
