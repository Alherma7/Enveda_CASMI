"""Ranker trained with Class 1 simulated across instrument families vs the ranker without class1_tims (sheet
docs/research/2026-11-10-class1-cross-instrument-sheet.md). Reads out-of-fold results only; the arms come from

    python scripts/train_ranker_gatefree.py --with-report-a --isdb-control --c1-share <share> \
        --data-c1 data/processed/ranker_gfi_c1x --data-c1t <empty folder> --tag _with_ra_c1x_<share> --no-save

and the control is data/processed/ranker_gfi/results_with_ra_notims_0.615. Report A (A2, A1) and report B (B2) are read
with the reference's order, z(ranker) + 0.25 * z(ISDB); the Class-2 training regime with the ranker alone. Paired by
molecule. class1_np is not compared: its tables change with the condition.

    python scripts/ranker_c1x_compare.py

Writes data/processed/ranker_gfi/c1x/summary.csv and prints the sheet's pre-fixed reading for share 0.615.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import config  # noqa: E402
from iceberg_ranker_posthoc import SLICES  # noqa: E402
from isdb_ranker_posthoc import aligned  # noqa: E402
from ranker_notims_compare import paired, reference_rr  # noqa: E402

BASE = config.DATA_PROCESSED_DIR / "ranker_gfi"
CONTROL = BASE / "results_with_ra_notims_0.615"
SHARES = (0.615, 0.45)
DECIDES = 0.615
A1_PASS, NO_HARM = 0.005, -0.005
C1_TABLES = {"arm": config.DATA_PROCESSED_DIR / "ranker_gfi_c1x", "control": config.DATA_PROCESSED_DIR / "ranker_gfi_c1"}


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--nodup", action="store_true",
                        help="arms trained on ranker_gfi_c1x_nodup (Class-1 groups whose truth matches >= 0.95 removed; "
                             "tags _with_ra_c1xnd_<share>)")
    args = parser.parse_args(argv)
    tag = "c1xnd" if args.nodup else "c1x"
    if args.nodup:
        C1_TABLES["arm"] = config.DATA_PROCESSED_DIR / "ranker_gfi_c1x_nodup"
    arms = {s: BASE / f"results_with_ra_{tag}_{s}" for s in SHARES}
    arms = {s: d for s, d in arms.items() if (d / "oof_groups.parquet").exists()}
    if not arms:
        raise SystemExit("no arm on disk: run train_ranker_gatefree.py first (see the docstring)")
    control_groups = pd.read_parquet(CONTROL / "oof_groups.parquet")
    rows = []
    for share, folder in arms.items():
        groups = pd.read_parquet(folder / "oof_groups.parquet")
        a = groups[groups["regime"] == "class2"].groupby("molecule")["rr_ranker"].mean()
        b = control_groups[control_groups["regime"] == "class2"].groupby("molecule")["rr_ranker"].mean()
        rows.append(paired(a, b, share, "class2", "ranker alone"))
        for label, cohort, _class1, source, saved_file, regime in SLICES:
            per = []
            for run, side in ((folder, "arm"), (CONTROL, "control")):
                table = pd.read_parquet((C1_TABLES[side] if source == "data_c1" else BASE) / f"{cohort}.parquet")
                saved = pd.read_parquet(run / saved_file)
                per.append(reference_rr(aligned(saved[saved["regime"] == regime], table, f"{label} {run.name}")))
            rows.append(paired(per[0], per[1], share, label, "ranker + 0.25 ISDB"))
    summary = pd.DataFrame(rows)
    out = BASE / tag
    out.mkdir(exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    if DECIDES in arms:
        pick = summary[summary["share"] == DECIDES].set_index("cut")
        a1, a2, c2 = pick.loc["A1 (class 1)"], pick.loc["A2 (class 2)"], pick.loc["class2"]
        harm = c2["mean"] < NO_HARM or a2["mean"] < NO_HARM
        verdict = ("FAILS" if harm or a1["mean"] < 0 else
                   "PASSES" if a1["mean"] >= A1_PASS and a1["ci_low"] > 0 else "GREY ZONE")
        print(f"\nshare {DECIDES} (decides): A1 {a1['mean']:+.4f} [{a1['ci_low']:+.4f}, {a1['ci_high']:+.4f}] (pass >= "
              f"{A1_PASS:+.3f} with CI > 0); A2 {a2['mean']:+.4f}, class 2 {c2['mean']:+.4f} (harm < {NO_HARM:+.3f}) "
              f"-> {verdict}")


if __name__ == "__main__":
    main()
