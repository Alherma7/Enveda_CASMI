"""Ranker trained without the class1_tims regime vs the reference recipe (sheet
docs/research/2026-10-13-ranker-without-tims-sheet.md). Reads out-of-fold results only; the arms come from

    python scripts/train_ranker_gatefree.py --with-report-a --isdb-control --c1-share <share> \
        --data-c1t <empty folder> --tag _with_ra_notims_<share> --no-save

and the control is data/processed/ranker_gfi/results_with_ra_ctrl_rb (share 0.8, class1_tims included).
Report A (A2, A1) and report B (B2) are read with the reference's own order, z(ranker) + 0.25 * z(ISDB); the training
regimes (class2 = tuning + internal_val_np + report B, class1_np) with the ranker alone. Paired by molecule.

    python scripts/ranker_notims_compare.py

Writes data/processed/ranker_gfi/notims/summary.csv and prints the sheet's pre-fixed reading for share 0.615.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import channel2, config, ranker, ranker_eval, simlib  # noqa: E402
from iceberg_ranker_posthoc import ISDB_U, SLICES  # noqa: E402
from isdb_ranker_posthoc import TAU, aligned  # noqa: E402

BASE = config.DATA_PROCESSED_DIR / "ranker_gfi"
CONTROL = BASE / "results_with_ra_ctrl_rb"
SHARES = (0.615, 0.45, 0.8)
DECIDES = 0.615
PASS_CLASS2, NO_HARM = 0.005, -0.005
TABLES = {"data": BASE, "data_c1": config.DATA_PROCESSED_DIR / "ranker_gfi_c1"}


def reference_rr(frame: pd.DataFrame) -> pd.Series:
    """RR@25 per molecule (mean of its draws) under z(ranker) + 0.25 * z(ISDB)."""
    score, isdb = frame["score"].to_numpy(np.float64), frame["isdb_sim"].to_numpy(np.float64)
    out, start = np.empty(len(frame)), 0
    for size in ranker.group_sizes(frame["group"].to_numpy()):
        part = slice(start, start + size)
        out[part] = channel2.standardize(score[part]) + ISDB_U * simlib.zscore(isdb[part])
        start += size
    rr = ranker_eval.group_rr(frame, out, TAU, free=True)
    return rr.groupby(frame.groupby("group")["molecule"].first().reindex(rr.index).to_numpy()).mean()


def paired(a: pd.Series, b: pd.Series, arm: float, cut: str, order: str) -> dict:
    common = a.index.intersection(b.index)
    return {"share": arm, "cut": cut, "order": order, **ranker_eval.paired_delta(a.loc[common], b.loc[common]),
            "control_mrr": float(b.loc[common].mean())}


def main():
    arms = {s: BASE / f"results_with_ra_notims_{s}" for s in SHARES}
    arms = {s: d for s, d in arms.items() if (d / "oof_groups.parquet").exists()}
    control_groups = pd.read_parquet(CONTROL / "oof_groups.parquet")
    rows = []
    for share, folder in arms.items():
        groups = pd.read_parquet(folder / "oof_groups.parquet")
        for regime in ("class2", "class1_np"):
            a = groups[groups["regime"] == regime].groupby("molecule")["rr_ranker"].mean()
            b = control_groups[control_groups["regime"] == regime].groupby("molecule")["rr_ranker"].mean()
            rows.append(paired(a, b, share, regime, "ranker alone"))
        for label, cohort, _class1, source, saved_file, regime in SLICES:
            table = pd.read_parquet(TABLES[source] / f"{cohort}.parquet")
            per = []
            for run in (folder, CONTROL):
                saved = pd.read_parquet(run / saved_file)
                per.append(reference_rr(aligned(saved[saved["regime"] == regime], table, f"{label} {run.name}")))
            rows.append(paired(per[0], per[1], share, label, "ranker + 0.25 ISDB"))
    summary = pd.DataFrame(rows)
    out = BASE / "notims"
    out.mkdir(exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    tims = control_groups[control_groups["regime"] == "class1_tims"].groupby("molecule")
    print(f"\nclass1_tims in the control (not scored by the arms, which do not contain it): ranker "
          f"{tims['rr_ranker'].mean().mean():.3f}, formula {tims['rr_formula'].mean().mean():.3f}")
    if DECIDES in arms:
        pick = summary[summary["share"] == DECIDES].set_index("cut")
        c2, a1, c1np = pick.loc["class2"], pick.loc["A1 (class 1)"], pick.loc["class1_np"]
        harm = a1["mean"] < NO_HARM or c1np["mean"] < NO_HARM
        verdict = "FAILS" if harm else "PASSES" if c2["mean"] >= PASS_CLASS2 and c2["ci_low"] > 0 else "GREY ZONE"
        print(f"\nshare {DECIDES} (decides): class 2 {c2['mean']:+.4f} [{c2['ci_low']:+.4f}, {c2['ci_high']:+.4f}] (pass >= "
              f"{PASS_CLASS2:+.3f} with CI > 0); A1 {a1['mean']:+.4f}, class1_np {c1np['mean']:+.4f} (harm < {NO_HARM:+.3f}) "
              f"-> {verdict}")


if __name__ == "__main__":
    main()
