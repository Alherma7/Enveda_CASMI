"""Do the rankers' report-A gains depend on how many spectra each molecule has? (isomer-bench follow-up,
2026-09-30). Compares the test-like draws (data/processed/ranker{,_c1}/report_a.parquet, ~2.4 spectra per
molecule, 5 draws) with every np-examples spectrum per molecule (data/processed/ranker{,_c1}_allspec, one draw,
~4.7 per molecule, built with `build_ranker_dataset.py --cohorts report_a --all-spectra`). Prediction =
0.83 x Class 2 + 0.17 x Class 1, per-molecule means; CI by paired bootstrap on the mixed per-molecule delta."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import evaluate, ranker, ranker_eval  # noqa: E402

P_CLASS1 = 0.17
MODELS = {"with-lib": ("ranker_r1r2.txt", -0.070), "no-lib": ("ranker_r1r2_nolib.txt", -0.020),
          "c1w": ("ranker_r1r2_c1w.txt", -0.004)}


def molecule_deltas(directory: Path) -> pd.DataFrame:
    """Per molecule: mean over draws of RR(model) - RR(formula v4), one column per model."""
    t = pd.read_parquet(directory / "report_a.parquet")
    mol = t.groupby("group")["molecule"].first()
    base = ranker_eval.group_rr(t, t["formula_score"].to_numpy(), 0.8)
    out = {"formula": base.groupby(mol.reindex(base.index).to_numpy()).mean()}
    for name, (fname, _) in MODELS.items():
        rr = ranker_eval.group_rr(t, ranker.predict(ranker.load(ROOT / "models/ranker" / fname), t), 0.8)
        out[name] = (rr - base).groupby(mol.reindex(rr.index).to_numpy()).mean()
    spectra = t.groupby("group")["n_spectra"].first()
    out["n_spectra"] = spectra.groupby(mol.reindex(spectra.index).to_numpy()).mean()
    return pd.DataFrame(out)


rows = []
for label, c2_dir, c1_dir in [("test-like draws", "ranker", "ranker_c1"), ("all spectra", "ranker_allspec", "ranker_c1_allspec")]:
    c2, c1 = molecule_deltas(ROOT / "data/processed" / c2_dir), molecule_deltas(ROOT / "data/processed" / c1_dir)
    common = c2.index.intersection(c1.index)
    for name, (_, lb) in MODELS.items():
        mixed = (1 - P_CLASS1) * c2.loc[common, name] + P_CLASS1 * c1.loc[common, name]
        low, high = evaluate.paired_bootstrap_ci(mixed.to_numpy(), random_state=0)
        rows.append({"queries": label, "model": name, "LB": lb, "class2": c2[name].mean(), "class1": c1[name].mean(),
                     "mixed": mixed.mean(), "ci_low": low, "ci_high": high, "n": len(common),
                     "spectra_c2": c2["n_spectra"].mean(), "formula_c2": c2["formula"].mean()})
result = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(result.round(4).to_string(index=False))
out = ROOT / "data/processed/bench"
out.mkdir(parents=True, exist_ok=True)
result.to_csv(out / "spectra_count_check.csv", index=False)
