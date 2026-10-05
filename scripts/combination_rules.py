"""Combination diagnosis on the dumped components (experiment sheet 2026-10-02, step 2).

Reads data/processed/bench/combination_components_<cohort>.pkl (scripts/dump_combination_components.py) and prints:
  1. the reference RR (lib + 16 analog + 4 z(FPNet) + 8 ISDB, gate 0.8) and each term alone;
  2. which term hands the win to a wrong candidate when the truth is not first (Class-2 condition);
  3. the per-molecule oracle ceiling of each weight (v, w, u), one at a time;
  4. one- and two-parameter rules against the reference, per molecule and paired;
  5. the joint grid of the three weights (v, w, u) against the reference.

    python scripts/combination_rules.py [--cohort A|B] [--smoke] [--save]

--save writes each table to data/processed/bench/combination_{terms,blame,oracle,rules,grid}_<cohort>.csv
(read by notebooks/11_combination.ipynb).
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import channel2, config, evaluate  # noqa: E402

P_CLASS1 = 0.17
W, V, U, TAU = 16.0, 4.0, 8.0, 0.8


def z(x):
    return channel2.standardize(x) if x is not None else None


def rr_of(row, score):
    score = np.where(row["lib"] >= TAU, channel2.GATE_BONUS + row["lib"], score)
    order = np.lexsort((row["mass_error"], -score))
    rank = int(np.flatnonzero(order == row["truth_position"])[0]) + 1
    return 1.0 / rank if rank <= config.TOPN else 0.0


def base_score(row, w=W, v=V, u=U):
    s = row["lib"] + w * row["analog"] + u * row["isdb"]
    return s if row["fp"] is None else s + v * z(row["fp"])


def features(row):
    """Molecule-level quantities a rule may condition on (no truth used)."""
    fz = z(row["fp"]) if row["fp"] is not None else np.zeros(len(row["lib"]))
    top = np.sort(fz)[::-1]
    return {"n": len(fz), "fp_gap": float(top[0] - top[1]) if len(top) > 1 else 0.0, "fp_top": float(top[0]) if len(top) else 0.0,
            "fp_sd": float(np.std(row["fp"])) if row["fp"] is not None else 0.0, "lib_max": float(row["lib"].max()),
            "analog_max": float(row["analog"].max()), "top_sim": row["top_analog_sim"]}


def ranks(x):
    """1 = best; candidates tied at the term's minimum (no information) share the last rank."""
    order = np.argsort(-x, kind="stable")
    r = np.empty(len(x)); r[order] = np.arange(1, len(x) + 1)
    r[x <= x.min()] = len(x)
    return r


def rules(med):
    """name -> score function(row, feats). `med` = cohort medians of the features (computed on the same cohort; the
    rules only use them as fixed scale constants)."""
    out = {"ref": lambda r, f: base_score(r)}
    for v in (2.0, 6.0, 8.0):
        out[f"v={v:g}"] = lambda r, f, v=v: base_score(r, v=v)
    for w in (4.0, 8.0, 32.0):
        out[f"w={w:g}"] = lambda r, f, w=w: base_score(r, w=w)
    for u in (4.0, 16.0):
        out[f"u={u:g}"] = lambda r, f, u=u: base_score(r, u=u)
    for p in (0.5, 1.0):  # FPNet weight grows with the raw spread of f.z (confident = wide spread)
        out[f"v*sd^{p:g}"] = lambda r, f, p=p: base_score(r, v=V * np.clip(f["fp_sd"] / med["fp_sd"], 0.25, 4.0) ** p)
    for p in (0.5, 1.0):  # FPNet weight grows with the top-1/top-2 gap
        out[f"v*gap^{p:g}"] = lambda r, f, p=p: base_score(r, v=V * np.clip((f["fp_gap"] + 1e-6) / med["fp_gap"], 0.25, 4.0) ** p)
    for p in (0.5, 1.0):  # analog weight grows with the best analog's spectral similarity
        out[f"w*sim^{p:g}"] = lambda r, f, p=p: base_score(r, w=W * np.clip(f["top_sim"] / med["top_sim"], 0.25, 4.0) ** p)
    for p in (0.5, 1.0):  # FPNet weight shrinks when the analog evidence is strong
        out[f"v/sim^{p:g}"] = lambda r, f, p=p: base_score(r, v=V / np.clip(f["top_sim"] / med["top_sim"], 0.25, 4.0) ** p)
    for wz in (1.0, 2.0, 4.0):  # analog standardized like FPNet
        out[f"z(analog)*{wz:g}"] = lambda r, f, wz=wz: r["lib"] + wz * z(r["analog"]) + U * r["isdb"] + V * z(r["fp"])
    for k in (3.0, 10.0, 60.0):  # reciprocal-rank fusion of the three ungated terms
        out[f"rrf k={k:g}"] = lambda r, f, k=k: (1 / (k + ranks(r["analog"])) + 1 / (k + ranks(z(r["fp"])))
                                                + (r["isdb_covered"].any()) * 1 / (k + ranks(r["isdb"])) + 1e-3 * r["lib"])
    return out


def mixed(per, tags):
    if "A2" in tags:
        return (1 - P_CLASS1) * per["A2"] + P_CLASS1 * per["A1"]
    return per[tags[0]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=("A", "B"), default="A")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    bench = config.DATA_PROCESSED_DIR / "bench"
    suffix = f"_{args.cohort}" + ("_smoke" if args.smoke else "")

    def save(frame, kind):
        if args.save:
            frame.to_csv(bench / f"combination_{kind}{suffix}.csv", index=False)

    name = f"combination_components{suffix}.pkl"
    with open(bench / name, "rb") as fh:
        rows = pickle.load(fh)
    tags = sorted({r["cond"] for r in rows}, reverse=True)  # A2 before A1
    live = [r for r in rows if "lib" in r and r["fp"] is not None]
    feats = [features(r) for r in live]
    ftab = pd.DataFrame(feats)
    med = ftab.median().to_dict()
    print(f"{len(rows):,} molecule-draws, {len(live):,} with the truth among the candidates; feature medians:")
    print(ftab.describe().loc[["25%", "50%", "75%"]].round(3).to_string())

    def table(fns):
        recs = [{"molecule": r["molecule"], "draw": r["draw"], "cond": r["cond"], "rule": n, "rr": 0.0}
                for r in rows if "lib" not in r or r["fp"] is None for n in fns]
        for r, f in zip(live, feats):
            recs += [{"molecule": r["molecule"], "draw": r["draw"], "cond": r["cond"], "rule": n, "rr": rr_of(r, fn(r, f))}
                     for n, fn in fns.items()]
        return pd.DataFrame(recs)

    # 1. each term alone
    solo = {"ref": lambda r, f: base_score(r), "lib only": lambda r, f: r["lib"].astype(float),
            "analog only": lambda r, f: r["analog"].astype(float), "fpnet only": lambda r, f: z(r["fp"]),
            "isdb only": lambda r, f: r["isdb"].astype(float), "no analog": lambda r, f: base_score(r, w=0.0),
            "no fpnet": lambda r, f: base_score(r, v=0.0), "no isdb": lambda r, f: base_score(r, u=0.0)}
    t = table(solo).groupby(["rule", "cond", "molecule"])["rr"].mean().groupby(["rule", "cond"]).mean().unstack("cond")
    print("\n1. mean RR@25, reference and terms alone / removed:")
    print(t.loc[list(solo)].round(4).to_string())
    save(t.loc[list(solo)].assign(mixed=mixed(t.loc[list(solo)], tags)).reset_index(), "terms")

    # 2. who hands the win to the wrong candidate (Class-2 condition, ungated truth not first)
    blame = []
    for r, f in zip(live, feats):
        if r["cond"] != tags[0]:
            continue
        s = np.where(r["lib"] >= TAU, channel2.GATE_BONUS + r["lib"], base_score(r))
        win, tr = int(np.lexsort((r["mass_error"], -s))[0]), r["truth_position"]
        if win == tr:
            continue
        if r["lib"][win] >= TAU:
            blame.append({"decider": "gate (lib>=0.8)"}); continue
        fz = z(r["fp"])
        parts = {"lib": r["lib"][win] - r["lib"][tr], "analog": W * (r["analog"][win] - r["analog"][tr]),
                 "fpnet": V * (fz[win] - fz[tr]), "isdb": U * (r["isdb"][win] - r["isdb"][tr])}
        blame.append({"decider": max(parts, key=parts.get), **parts,
                      "fp_prefers_truth": parts["fpnet"] < 0, "analog_prefers_truth": parts["analog"] < 0})
    b = pd.DataFrame(blame)
    save(b, "blame")
    print(f"\n2. truth not first in {len(b):,} {tags[0]} molecule-draws; term with the largest (winner - truth) contribution:")
    print(b["decider"].value_counts().to_string())
    print(b.groupby("decider")[["lib", "analog", "fpnet", "isdb"]].median().round(2).to_string())
    print("FPNet prefers the truth over the winner: %.1f%% | analogs prefer the truth: %.1f%%"
          % (100 * b["fp_prefers_truth"].mean(), 100 * b["analog_prefers_truth"].mean()))

    # 3. oracle ceiling per weight
    grids = {"v": [("v", x) for x in (0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 1000.0)],
             "w": [("w", x) for x in (0.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 1000.0)],
             "u": [("u", x) for x in (0.0, 2.0, 4.0, 8.0, 16.0, 32.0, 1000.0)]}
    print("\n3. oracle per molecule (best value of ONE weight, same for the molecule's draws), delta vs reference:")
    oracle = []
    for knob, grid in grids.items():
        fns = {f"{k}={x:g}": (lambda r, f, k=k, x=x: base_score(r, **{k: x})) for k, x in grid}
        per = table(fns).groupby(["cond", "molecule", "rule"])["rr"].mean().unstack("rule")
        ref_col = f"{knob}={dict(v=V, w=W, u=U)[knob]:g}"
        gain = (per.max(axis=1) - per[ref_col]).unstack("cond")
        oracle.append({"weight": knob, **{c: gain[c].mean() for c in tags}, "mixed": mixed(gain, tags).mean()})
        print(f"  {knob}: " + " | ".join(f"{c} +{gain[c].mean():.4f}" for c in tags) + f" | mixed +{mixed(gain, tags).mean():.4f}"
              + "   global best: " + ", ".join(f"{c} {per.xs(c).mean().idxmax()} ({per.xs(c).mean().max() - per.xs(c)[ref_col].mean():+.4f})" for c in tags))

    save(pd.DataFrame(oracle), "oracle")

    def against_reference(fns):
        per = table(fns).groupby(["rule", "cond", "molecule"])["rr"].mean()
        ref = per.xs("ref").unstack("cond")
        out = []
        for n in fns:
            if n == "ref":
                continue
            delta = per.xs(n).unstack("cond") - ref
            m = mixed(delta, tags).dropna()
            lo, hi = evaluate.paired_bootstrap_ci(m.to_numpy(), random_state=config.RANDOM_STATE)
            out.append({"rule": n, **{c: delta[c].mean() for c in tags}, "mixed": m.mean(), "ci_low": lo, "ci_high": hi})
        return ref, pd.DataFrame(out)

    # 4. rules
    ref, out = against_reference(rules(med))
    print("\n4. rules, delta vs reference (" + " | ".join(f"{c} {ref[c].mean():.4f}" for c in tags) + f" | mixed {mixed(ref, tags).mean():.4f}):")
    print(out.round(4).to_string(index=False))
    save(out, "rules")

    # 5. joint grid of the three weights
    fns = {"ref": lambda r, f: base_score(r)}
    for v in (2.0, 3.0, 4.0):
        for w in (16.0, 24.0, 32.0):
            for u in (8.0, 12.0, 16.0, 24.0, 32.0):
                if (v, w, u) != (V, W, U):
                    fns[f"{v:g},{w:g},{u:g}"] = lambda r, f, v=v, w=w, u=u: base_score(r, w=w, v=v, u=u)
    _, out = against_reference(fns)
    out[["v", "w", "u"]] = out["rule"].str.split(",", expand=True).astype(float)
    print(f"\n5. joint grid (v, w, u), {len(out) + 1} combinations with the reference, delta vs reference:")
    print(out.sort_values("mixed", ascending=False).round(4).to_string(index=False))
    save(out, "grid")


if __name__ == "__main__":
    main()
