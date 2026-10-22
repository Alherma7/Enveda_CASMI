"""Step 0 follow-up (docs/research/2026-10-22-frigid-submission-feasibility-sheet.md, P0d): cost of a WRONG FRIGID
insertion at rank k (1..25) on report A Class 2 regime, on all groups and on the selector's lowest-score quarter,
and the truth-rank distribution in that quarter. Reads the rows the same way as frigid_feasibility_step0.py."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.frigid_feasibility_step0 import load_rows  # noqa: E402

rows = load_rows()
ranks, tops = [], []
for g, d in rows.groupby("group", sort=False):
    d = d.sort_values("score", ascending=False, kind="stable")
    ranks.append(int(np.flatnonzero(d.label.values == 1)[0]) + 1)
    tops.append(d.score.iat[0])
ranks, tops = np.array(ranks), np.array(tops)
sel = tops <= np.quantile(tops, 0.25)
rr = np.where(ranks <= 25, 1.0 / ranks, 0.0)
for name, m in (("all", np.ones_like(sel)), ("selector quarter", sel)):
    r = ranks[m]
    print(f"{name}: n {m.sum()}, base RR {rr[m].mean():.3f}, truth rank 1 {np.mean(r == 1):.1%}, 2-5 "
          f"{np.mean((r >= 2) & (r <= 5)):.1%}, 6-25 {np.mean((r >= 6) & (r <= 25)):.1%}, >25 {np.mean(r > 25):.1%}")
    for k in (1, 2, 3, 5, 10, 25):
        new = np.where(r >= k, r + 1, r)
        after = np.where(new <= 25, 1.0 / new, 0.0)
        print(f"   wrong insert at rank {k:2d}: cost per group {after.mean() - rr[m].mean():+.4f}")
