"""PubChem-only channel on report A / B (docs/research/2026-10-03-reach-experiment-sheet.md).

Two sides, measured on notebook 05's draws with the reference configuration (kernel v23):
  cost     the truth IS in the pool (the report cohorts as they are): PubChem-only structures inserted at fixed
           slots push it down. Exact: only the truth's base rank, the molecule's best library score and the number
           of PubChem-only structures matter.
  benefit  the truth is NOT in the pool but is in PubChem (simulated: the truth leaves the pool and joins its
           PubChem window): where does FPNet rank it among the PubChem-only structures, i.e. which slot does it get?

Stage 1 (parallel, cached per molecule in data/processed/pubchem_channel/fp/): FPNet-bit fingerprints of the
molecule's PubChem window (+-CACHE_PPM around the truth's mass) and of the truth itself.
Stage 2: per draw, FPNet logits -> one row per (cohort condition, draw, molecule) in rows_<cohort>.parquet.
`--analyze` prints the cost / benefit / break-even table for a grid of designs from the saved rows.

    python scripts/pubchem_channel_report.py --cohort A|B [--workers 12] [--limit N]
    python scripts/pubchem_channel_report.py --analyze

Needs scripts/dump_combination_components.py's output (base rank and library score per molecule and draw).
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import channel2, class2eval, config, data, features, fpnet, fpnet_data, pubchem_channel  # noqa: E402
from src import pool as pool_mod  # noqa: E402

TIER = ROOT / "data" / "external" / "pubchem" / "tier"
OUT = config.DATA_PROCESSED_DIR / "pubchem_channel"
BITS = config.DATA_PROCESSED_DIR / "fpnet" / "bits.npy"
SHIPPED = [("models/fpnet/s_ctr_aug/best.pt", "single"), ("models/fpnet/m_ctr_aug/best.pt", "merged")]
SPEC_COLS = ["inchikey14", "precursor_mz", "adduct", "instrument_type", "ionization_mode", "collision_energy_ev",
             "ms2_mzs", "ms2_normalized_intensities"]
CACHE_PPM, PPM = 12.0, 8.5
N_MORGAN2 = None  # set in main: how many selected bits come from the Morgan radius-2 block (pass 1)
P_CLASS1 = 0.17
_W = {}


def _init(tier_dir, bits):
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    _W.update(tier=pubchem_channel.PubChemTier(tier_dir), bits=bits)


def _cache_one(task):
    key, truth_smiles, mass = task
    dest = OUT / "fp" / f"{key}.npz"
    if dest.exists():
        return key, -1
    tier = _W["tier"]
    tol = mass * CACHE_PPM / 1e6
    lo, hi = int(np.searchsorted(tier.mass, mass - tol, "left")), int(np.searchsorted(tier.mass, mass + tol, "right"))
    smiles = tier.window(mass, CACHE_PPM)
    fps, ok = pubchem_channel.selected_fingerprints([truth_smiles] + smiles, _W["bits"])
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, fp=np.packbits(fps, axis=1), ok=ok, mass=np.concatenate([[mass], np.asarray(tier.mass[lo:hi])]))
    tmp.replace(dest)
    return key, len(smiles)


def cohort_setup(cohort, pool):
    if cohort == "A":
        held, libs, tags = fpnet_data.load_cohorts()["report_a"], (class2eval.REPORT_LIB,), ("A2", "A1")
    else:
        held, libs, tags = fpnet_data.load_cohorts()["report_b"], class2eval.REPORT_B_LIBS, ("B2",)
    return [k for k in held if k in pool.row_of], libs, tags


def averaged_logits(models, q) -> dict:
    per_view = [fpnet.molecule_logits(m, q, view) for m, view in models]
    z = {}
    for key in set().union(*per_view):
        found = [out[key] for out in per_view if out.get(key) is not None]
        z[key] = np.mean(found, axis=0) if found else None
    return z


def run(args):
    global N_MORGAN2
    (OUT / "fp").mkdir(parents=True, exist_ok=True)
    bits = np.load(BITS)
    N_MORGAN2 = int((bits < 4096).sum())
    assert np.all(np.diff(bits) > 0), "bit selection not sorted: the pass-1 block would not be a prefix"
    pool = pool_mod.load_pool()
    fp_packed = pool_mod.load_fpnet_fingerprints(name="fp_fpnet.npy")
    held, libs, tags = cohort_setup(args.cohort, pool)
    if args.limit:
        held = held[: args.limit]
    tasks = [(k, pool.smiles[pool.row_of[k]], float(pool.neutral_mass[pool.row_of[k]])) for k in held]

    import multiprocessing as mp
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(TIER, bits)) as workers:
        sizes = []
        for done, (_key, n) in enumerate(workers.imap_unordered(_cache_one, tasks, chunksize=1), 1):
            sizes.append(n)
            if done % 25 == 0 or done == len(tasks):
                new = [s for s in sizes if s >= 0]
                print(f"[{time.time() - t0:5.0f}s] stage 1: {done}/{len(tasks)} molecules"
                      + (f", median window {int(np.median(new)):,}" if new else " (cached)"), flush=True)

    with open(config.DATA_PROCESSED_DIR / "bench" / f"combination_components_{args.cohort}.pkl", "rb") as fh:
        comps = {(r["molecule"], r["draw"], r["cond"]): r for r in pickle.load(fh)}
    import combination_rules as cr
    models = [(fpnet.load_checkpoint(ROOT / ck, "cpu")[0], view) for ck, view in SHIPPED]
    meta = data.load_metadata(config.TRAIN_PARQUET)
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
    query_pool = meta.index[meta["inchikey14"].isin(set(held)) & meta["ingest_lib"].isin(libs)]
    excl = class2eval.pool_exclusions(set(fpnet_data.load_cohorts()["report_a" if args.cohort == "A" else "report_b"]), pool)
    n_draws = 1 + max(d for _m, d, _c in comps)
    rows = []
    for d in range(n_draws):
        q = data.load_rows_by_position(config.TRAIN_PARQUET, class2eval.sample_query_rows(meta, query_pool, counts, seed=d),
                                       columns=SPEC_COLS)
        q["molecule_id"] = q["inchikey14"]
        z_all = averaged_logits(models, q)
        q["nm"] = features.neutral_mass(q["precursor_mz"].to_numpy(), q["adduct"].to_numpy())
        targets = q.groupby("molecule_id")["nm"].median().to_dict()
        for key in held:
            z, target = z_all.get(key), targets.get(key, np.nan)
            if z is None or np.isnan(target):
                continue
            z = np.asarray(z, dtype=np.float32)
            cache = np.load(OUT / "fp" / f"{key}.npz")
            inside = np.abs(cache["mass"][1:] - target) <= target * PPM / 1e6
            fp = np.unpackbits(cache["fp"], axis=1, count=len(z)).astype(np.float32)
            truth_fz = float(fp[0] @ z)
            cand, ok = fp[1:][inside], cache["ok"][1:][inside]
            full = np.where(ok, cand @ z, -np.inf)
            first = np.where(ok, cand[:, :N_MORGAN2] @ z[:N_MORGAN2], -np.inf)
            truth_first = float(fp[0, :N_MORGAN2] @ z[:N_MORGAN2])
            top = np.sort(full)[::-1][:25]
            rec = {"molecule": key, "draw": d, "n_window": int(inside.sum()), "truth_fz": truth_fz,
                   "truth_in_window": bool(abs(cache["mass"][0] - target) <= target * PPM / 1e6),
                   "pc_top": float(top[0]) if len(top) else np.nan,
                   "j_exact": 1 + int((full > truth_fz).sum())}
            for n1 in (1000, 2000, 5000):  # two-pass: the truth survives pass 1 if fewer than n1 beat its partial score
                survives = int((first > truth_first).sum()) < n1
                if len(full) > n1 and survives:
                    kept = np.argsort(-first, kind="stable")[: n1 - 1]
                    rec[f"j_n{n1}"] = 1 + int((full[kept] > truth_fz).sum())
                else:
                    rec[f"j_n{n1}"] = rec["j_exact"] if survives else 10**6
            win = pool_mod.window(pool, target, PPM)
            pool_fz = pool_mod.fp_dot(fp_packed[win], z) if len(win) else np.zeros(0, np.float32)
            keys = pool.inchikey14[win]
            for tag in tags:
                comp = comps.get((key, d, tag))
                keep = np.ones(len(win), dtype=bool)
                if tag != "A1":  # the Class-2 conditions drop the held-out cohort's train-only pool rows
                    keep = np.fromiter((k not in excl for k in keys), dtype=bool, count=len(keys))
                not_truth = keep & (keys != key)
                row = dict(rec, cond=tag, pool_best=float(pool_fz[keep].max()) if keep.any() else np.nan,
                           pool_best_excl=float(pool_fz[not_truth].max()) if not_truth.any() else np.nan)
                if comp is not None and "lib" in comp and comp["fp"] is not None:
                    score = np.where(comp["lib"] >= cr.TAU, channel2.GATE_BONUS + comp["lib"], cr.base_score(comp))
                    order = np.lexsort((comp["mass_error"], -score))
                    row.update(base_rank=int(np.flatnonzero(order == comp["truth_position"])[0]) + 1,
                               n_base=len(order), lib_max=float(comp["lib"].max()),
                               lib_max_excl=float(np.delete(comp["lib"], comp["truth_position"]).max()) if len(order) > 1 else 0.0)
                rows.append(row)
        print(f"[{time.time() - t0:5.0f}s] draw {d} done", flush=True)
    table = pd.DataFrame(rows)
    dest = OUT / (f"rows_{args.cohort}" + ("_smoke" if args.limit else "") + ".parquet")
    table.to_parquet(dest, index=False)
    print(f"wrote {dest} ({len(table):,} rows)")


def rank_after(rank: float, slots, n_pc: int) -> float:
    """The truth's rank after `min(n_pc, len(slots))` PubChem-only structures enter at `slots`."""
    if not np.isfinite(rank):
        return rank
    used = sorted(slots)[: int(n_pc)]
    position, left = 0, int(rank)
    while left:
        position += 1
        if position not in used:
            left -= 1
    return position


def rr(rank) -> float:
    return 1.0 / rank if np.isfinite(rank) and rank <= config.TOPN else 0.0


DESIGNS = {
    "gentle 4,8,12,16,20": dict(gentle=(4, 8, 12, 16, 20)),
    "aggressive 2,4,6,8,10": dict(gentle=(2, 4, 6, 8, 10)),
    "3,6,9,12,15": dict(gentle=(3, 6, 9, 12, 15)),
    "5,10,15,20,25": dict(gentle=(5, 10, 15, 20, 25)),
    "tail 21-25": dict(gentle=(21, 22, 23, 24, 25)),
    "2,3 then 6,9,12": dict(gentle=(2, 3, 6, 9, 12)),
}


def evaluate_design(t: pd.DataFrame, gentle, aggressive=None, rel=np.inf, tau=0.8, j_col="j_n2000"):
    """Per row: cost (delta RR with the truth in the pool) and benefit (RR of a truth that is only in PubChem)."""
    cost, benefit = np.zeros(len(t)), np.zeros(len(t))
    for i, r in enumerate(t.itertuples()):
        n_pc = min(r.n_window, 12)
        # cost side: the truth is a pool candidate, the PubChem list does not hold it
        if np.isfinite(r.base_rank) and r.lib_max < tau and n_pc:
            slots = aggressive if aggressive and (not np.isfinite(r.pool_best) or r.pc_top - r.pool_best > rel) else gentle
            cost[i] = rr(rank_after(r.base_rank, slots, n_pc)) - rr(r.base_rank)
        # benefit side: the truth left the pool and sits in the PubChem list at position j
        j = getattr(r, j_col)
        if r.truth_in_window and r.lib_max_excl < tau and j <= len(gentle):
            top = max(r.pc_top, r.truth_fz) if np.isfinite(r.pc_top) else r.truth_fz
            slots = aggressive if aggressive and (not np.isfinite(r.pool_best_excl) or top - r.pool_best_excl > rel) else gentle
            benefit[i] = 1.0 / sorted(slots)[j - 1]
    return cost, benefit


def analyze(save=False):
    saved = []
    frames = {c: pd.read_parquet(OUT / f"rows_{c}.parquet") for c in ("A", "B") if (OUT / f"rows_{c}.parquet").exists()}
    for cohort, t in frames.items():
        t["base_rank"] = t["base_rank"].fillna(np.inf)
        t[["lib_max", "lib_max_excl"]] = t[["lib_max", "lib_max_excl"]].fillna(0.0)
        print(f"\n=== report {cohort}: {t['molecule'].nunique()} molecules, {len(t):,} rows ===")
        c2 = t[t["cond"] != "A1"]
        print(f"PubChem-only window size: median {int(c2['n_window'].median()):,}, p90 {int(c2['n_window'].quantile(0.9)):,}, "
              f"max {int(c2['n_window'].max()):,}; truth inside the +-{PPM} ppm window: {c2['truth_in_window'].mean():.1%}")
        for col in ("j_exact", "j_n1000", "j_n2000", "j_n5000"):
            j = c2[col]
            print(f"  truth's position among PubChem-only ({col}): 1st {np.mean(j == 1):.1%} | top 2 {np.mean(j <= 2):.1%} | "
                  f"top 5 {np.mean(j <= 5):.1%} | top 12 {np.mean(j <= 12):.1%}")
        rel = (np.maximum(c2["pc_top"], c2["truth_fz"]) - c2["pool_best_excl"]).dropna()
        rel_cost = (c2["pc_top"] - c2["pool_best"]).dropna()
        print("  best PubChem-only f.z minus best pool f.z, truth in PubChem (benefit side): "
              + " | ".join(f"p{q} {rel.quantile(q / 100):+.0f}" for q in (10, 25, 50, 75, 90)))
        print("  same, truth in the pool (cost side):                                       "
              + " | ".join(f"p{q} {rel_cost.quantile(q / 100):+.0f}" for q in (10, 25, 50, 75, 90)))
        out = []
        designs = dict(DESIGNS)
        for threshold in rel_cost.quantile([0.5, 0.75, 0.9]).round(0).tolist():
            designs[f"gentle, aggressive if rel > {threshold:+.0f}"] = dict(gentle=(4, 8, 12, 16, 20), aggressive=(2, 4, 6, 8, 10), rel=threshold)
        for name, kw in designs.items():
            for tau in (0.8, 0.9):
                cost, benefit = evaluate_design(t, tau=tau, **kw)
                per = t.assign(cost=cost, benefit=benefit).groupby(["cond", "molecule"])[["cost", "benefit"]].mean()
                rec = {"design": name, "lib_tau": tau, "slots": ",".join(map(str, kw["gentle"])),
                       "conditional": "aggressive" in kw}
                for cond in per.index.get_level_values("cond").unique():
                    rec[f"cost_{cond}"] = per.xs(cond)["cost"].mean()
                c2_name = "A2" if cohort == "A" else "B2"
                rec["benefit_RR"] = per.xs(c2_name)["benefit"].mean()
                # break-even share of out-of-pool-in-PubChem molecules, for 40 % of the test in the pool as Class 2
                loss = 0.40 * rec[f"cost_{c2_name}"] + (P_CLASS1 * rec["cost_A1"] if "cost_A1" in rec else 0.0)
                rec["break_even_share"] = -loss / rec["benefit_RR"] if rec["benefit_RR"] > 0 else np.inf
                for share in (0.05, 0.10, 0.20):
                    rec[f"net@{share:.0%}"] = loss + share * rec["benefit_RR"]
                out.append(rec)
        print(pd.DataFrame(out).round(4).to_string(index=False))
        saved.append(pd.DataFrame(out).assign(cohort=cohort))
    if save:  # read by notebooks/12_reach_and_discards.ipynb
        pd.concat(saved).to_csv(OUT / "designs.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", choices=("A", "B"), default="A")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=None, help="molecules (smoke test only)")
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--save", action="store_true", help="with --analyze: write the design table to designs.csv")
    args = parser.parse_args()
    analyze(args.save) if args.analyze else run(args)


if __name__ == "__main__":
    main()
