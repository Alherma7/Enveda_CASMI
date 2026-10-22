"""Step 1 recount (docs/research/2026-10-22-frigid-submission-feasibility-sheet.md): with the fast configuration
(125 s per spectrum) N grows, so the selector reaches deeper into our list; s, f and the wrong-insert cost are
re-measured at that depth on report A (Class 2 regime, out-of-fold scores) and the central case recomputed."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.frigid_feasibility_step0 import load_rows  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
pg = pd.read_parquet(ROOT / "data/processed/frigid_feasibility/step0_groups.parquet")
rows = load_rows()
rank = {}
for g, d in rows.groupby("group", sort=False):
    d = d.sort_values("score", ascending=False, kind="stable")
    rank[g] = int(np.flatnonzero(d.label.values == 1)[0]) + 1
pg["rank"] = pg.group.map(rank)
SECONDS, BUDGET, TEST = 125.0, 6.5 * 3600, 400
N = min(int(BUDGET // SECONDS), int(0.84 * TEST))
H_SCALE = 3 / 4  # top-1 kept 3 of the 4 unseen hits of the slow configuration
print(f"N = {N} spectra ({N / TEST:.0%} of the test)")
for share in (0.25, N / TEST / 0.72, N / TEST):  # quarter (step 0), depth among non-Class-1 (LB-fitted 28 % C1), raw
    share = min(share, 1.0)
    cut = pg.top_score.quantile(share)
    sel = pg[pg.top_score <= cut]
    rcut = pg["red_top_0.7"].replace(-np.inf, np.nan).quantile(share)
    f = pg.loc[pg["red_top_0.7"] <= rcut, "f1_0.7"].mean()
    s = 1 - sel.top1_ok.mean()
    r = sel["rank"].to_numpy()
    base = np.where(r <= 25, 1 / r, 0).mean()
    out = []
    for k in (1, 2, 3, 5):
        new = np.where(r >= k, r + 1, r)
        cost = np.where(new <= 25, 1 / new, 0).mean() - base
        for h in (0.05 * H_SCALE / 0.75, 0.10 * H_SCALE, 0.20 * H_SCALE):
            for p3 in (0.5, 0.7):
                net = s * h * f / k + (1 - p3) * cost * (1 - h * f)
                out.append({"k": k, "h": round(h, 3), "p3": p3, "gain": N * net / TEST, "cost": cost})
    t = pd.DataFrame(out)
    print(f"\nselector depth {share:.0%}: n {len(sel)}, s {s:.2f}, f {f:.2f}, base RR {base:.3f}")
    print(t.pivot_table(index=["h", "p3"], columns="k", values="gain").round(4).to_string())
    print("cost per selected molecule by k:", t.groupby("k").cost.first().round(4).to_dict())
