"""Learned-comparator premise (sheet docs/research/2026-10-13-learned-comparator-premise-sheet.md): does a pretrained
spectrum-pair model (MS2DeepScore, Zenodo 10.5281/zenodo.13897744, CC BY 4.0) tell "the best library candidate is the
right molecule" from "it is a look-alike" better than what we already have? CPU only, three steps:

    python scripts/comparator_premise.py pairs       # project environment: groups, query/reference pairs, raw spectra
    <isolated python> scripts/comparator_embed.py <model.pt>   # environment with ms2deepscore: one embedding per spectrum
    python scripts/comparator_premise.py analyse     # project environment: features, the two judges, summary.json

Judges (rule fixed in the sheet: the zone AUC must rise by >= 0.03 with a molecule-bootstrap CI above 0 in BOTH):
  report A   A1 + A2 of the 2026-10-08 premise (data/processed/libmatch/groups.parquet): current features vs
             current + comparator. May be inflated: the model trained on the public spectra of these molecules.
  test instrument   "same molecule" cases from class1_tims (molecules with public spectra, as the test's Class 1) and
             "look-alike" cases from cohort E (enveda-180-only molecules, in no public library: the model never saw
             them, as the test's Class 2). Same instrument and source on both sides. Base = the library score alone.
Added before any result, not in the sheet: the test-instrument judge is also read with non-timsTOF reference spectra
only, because class1_tims references are never timsTOF by construction while cohort E's can be. That confound is
large (audit of 2026-10-13: "the best reference is timsTOF" alone separates the judge's two cases with AUC 0.97), so the
test-instrument judge cannot decide on its own and the restricted reading has few look-alike cases.
`acting` in summary.json is the MRR reading of report A: the best library candidate goes first when the classifier
says it is the truth and is dropped below otherwise (optimistic: the classifier is cross-fitted on report A itself).

Writes data/processed/comparator/{groups,pairs,spectra}.parquet, then {features.parquet, summary.json}.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import config, data, evaluate, features, fpnet_data, ranker, ranker_data, similarity  # noqa: E402
from src import pool as pool_mod  # noqa: E402
from build_ranker_dataset import SPEC_COLS  # noqa: E402
from iceberg_ranker_posthoc import query_draws  # noqa: E402
from libmatch_premise import BASE, PPM, TOL, ZONE, oof_probability, prepared, reference_masks, zone_auc_difference  # noqa: E402

P = config.DATA_PROCESSED_DIR
OUT = P / "comparator"
MS = ["ms_max", "ms_mean", "ms_best", "ms_min_query", "ms_minus_lib"]
PASS = 0.03


def table_groups(path: Path, name: str) -> pd.DataFrame:
    """One row per group of a ranker table: the best library candidate, whether it is the truth, its library score."""
    frame = pd.read_parquet(path, columns=["group", "molecule", "draw", "candidate", "lib", "label"])
    lib, label, cand = frame["lib"].to_numpy(np.float64), frame["label"].to_numpy(), frame["candidate"].to_numpy()
    molecule, draw, ids = frame["molecule"].to_numpy(), frame["draw"].to_numpy(), frame["group"].to_numpy()
    rows, start = [], 0
    for size in ranker.group_sizes(ids):
        part = lib[start:start + size]
        top = start + int(np.argmax(part))
        if lib[top] > 0:
            rows.append({"slice": name, "group": int(ids[start]), "molecule": molecule[start], "draw": int(draw[start]),
                         "top": cand[top], "lib_max": float(lib[top]), "y": int(label[top] == 1),
                         "lib_second": float(np.sort(part)[-2]) if size > 1 else 0.0})
        start += size
    return pd.DataFrame(rows)


def slice_pairs(groups: pd.DataFrame, queries: dict, meta: pd.DataFrame, mass: np.ndarray, ref_mask: np.ndarray, name: str,
                log) -> tuple:
    """(pairs of the slice, raw spectra rows used): every query spectrum of a group against every reference spectrum
    of its best library candidate inside the precursor window; the best entropy similarity must be the table's `lib`."""
    query_frame = pd.concat(queries.values()).pipe(lambda d: d[~d.index.duplicated()])
    q_spec = prepared(query_frame)
    ref_rows = meta.index[ref_mask & meta["inchikey14"].isin(set(groups["top"])).to_numpy() & ~np.isnan(mass)]
    ref_frame = data.load_rows_by_position(config.TRAIN_PARQUET, ref_rows, columns=[*SPEC_COLS, "ingest_lib"])
    r_spec = prepared(ref_frame)
    by_key = {key: idx.tolist() for key, idx in ref_frame[ref_frame.index.isin(list(r_spec))].groupby("inchikey14").groups.items()}
    rows, worst, missing = [], 0.0, 0
    for g in groups.itertuples():
        best = -1.0
        for qp in queries[(g.molecule, g.draw)].index:
            q = q_spec.get(qp)
            if q is None:
                continue
            for rp in by_key.get(g.top, ()):
                r = r_spec[rp]
                if abs(r["mass"] - q["mass"]) > q["mass"] * PPM / 1e6:
                    continue
                ent = similarity.entropy_similarity(*q["w"], *r["w"], TOL)
                rows.append((name, g.group, int(qp), int(rp), float(ent), int(r["tims"]), int(q["adduct"] == r["adduct"])))
                best = max(best, ent)
        if best < 0:
            missing += 1
        else:
            worst = max(worst, abs(best - g.lib_max))
    log(f"{name}: {len(groups):,} groups, {len(r_spec):,} reference spectra of {len(by_key):,} structures, {len(rows):,} "
        f"pairs; recomputed library score differs from the table by at most {worst:.2g}; groups without a pair: {missing}")
    if worst > 1e-4 or missing:
        raise ValueError(f"{name}: the rebuilt spectra do not reproduce the table's library score")
    pairs = pd.DataFrame(rows, columns=["slice", "group", "q", "r", "ent", "r_tims", "same_adduct"])
    used = pd.concat([query_frame.loc[sorted(set(pairs["q"]))], ref_frame.loc[sorted(set(pairs["r"]))]])
    return pairs, used[~used.index.duplicated()]


def make_pairs(log) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = data.load_metadata(config.TRAIN_PARQUET)
    mass = features.neutral_mass(meta["precursor_mz"].to_numpy(), meta["adduct"].to_numpy())
    cohorts, pool = fpnet_data.load_cohorts(), pool_mod.load_pool()
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
    ref_a2, ref_a1, keys_a = reference_masks(meta, cohorts, pool)
    old = pd.read_parquet(P / "libmatch" / "groups.parquet", columns=["slice", "group", "molecule", "draw", "top", "lib_max", "y"])

    tims_rows = pd.read_parquet(config.TRAIN_PARQUET, columns=["inchikey14", "ingest_lib", "instrument_type"])
    keys_t = ranker_data.class1_tims_keys(tims_rows)
    del tims_rows
    tims_pairs = {f"{key}|enveda-180" for key in keys_t}
    ref_t = ~(meta["inchikey14"] + "|" + meta["ingest_lib"]).isin(tims_pairs).to_numpy()
    keys_e = ranker_data.e180_only(meta, cohorts["internal_val"])
    ref_e = ~meta["inchikey14"].isin(set(keys_e)).to_numpy()

    jobs = (("A2", old[old["slice"] == "A2"], keys_a, "report_a", False, ref_a2),
            ("A1", old[old["slice"] == "A1"], keys_a, "report_a", True, ref_a1),
            ("T1", table_groups(P / "ranker_gfi_c1t" / "class1_tims.parquet", "T1"), keys_t, "class1_tims", True, ref_t),
            ("E2", table_groups(P / "ranker_gfi_e180" / "e180.parquet", "E2"), keys_e, "e180", False, ref_e))
    all_groups, all_pairs, all_spectra = [], [], []
    for name, groups, keys, cohort, class1, ref_mask in jobs:
        queries = query_draws(meta, keys, cohort, class1, counts)
        pairs, used = slice_pairs(groups.reset_index(drop=True), queries, meta, mass, ref_mask, name, log)
        all_groups.append(groups)
        all_pairs.append(pairs)
        all_spectra.append(used)
    spectra = pd.concat(all_spectra)
    spectra = spectra[~spectra.index.duplicated()]
    positive = np.array([not (isinstance(a, str) and a.endswith("-")) for a in spectra["adduct"]])
    out = pd.DataFrame({"position": spectra.index.to_numpy(), "mzs": spectra["ms2_mzs"].to_numpy(),
                        "intensities": spectra["ms2_normalized_intensities"].to_numpy(),
                        "precursor_mz": spectra["precursor_mz"].to_numpy(np.float64),
                        "ionmode": np.where(positive, "positive", "negative")})
    pd.concat(all_groups, ignore_index=True).to_parquet(OUT / "groups.parquet", index=False)
    pd.concat(all_pairs, ignore_index=True).to_parquet(OUT / "pairs.parquet", index=False)
    out.to_parquet(OUT / "spectra.parquet", index=False)
    log(f"wrote {len(out):,} spectra to embed in {OUT}")


def group_features(pairs: pd.DataFrame) -> pd.DataFrame:
    """Comparator features of the best library candidate per (slice, group), from its (query, reference) pairs."""
    rows = []
    for (name, group), sub in pairs.groupby(["slice", "group"], sort=False):
        per_query = sub.groupby("q")["ms"].max()
        best = sub.loc[sub["ent"].idxmax()]
        rows.append({"slice": name, "group": group, "ms_max": sub["ms"].max(), "ms_mean": sub["ms"].mean(),
                     "ms_best": best["ms"], "ms_min_query": per_query.min(), "ms_minus_lib": best["ms"] - best["ent"],
                     "n_pairs": len(sub)})
    return pd.DataFrame(rows)


def judge(table: pd.DataFrame, base: list, label: str) -> dict:
    table = table.reset_index(drop=True).copy()
    table["p_base"] = oof_probability(table, base)
    table["p_new"] = oof_probability(table, base + MS)
    zone = zone_auc_difference(table)
    y = table["y"].to_numpy()
    in_zone = ((table["lib_max"] >= ZONE[0]) & (table["lib_max"] < ZONE[1])).to_numpy()
    single = {c: {"auc": float(roc_auc_score(y, table[c])), "auc_zone": float(roc_auc_score(y[in_zone], table.loc[in_zone, c]))}
              for c in ["lib_max", *MS]}
    acting = {}
    if {"rr", "rr_top_first", "rr_drop_top"} <= set(table.columns):
        for tag in ("base", "new"):
            table[f"rr_{tag}"] = np.where(table[f"p_{tag}"] >= 0.5, table["rr_top_first"], table["rr_drop_top"])
        table["rr_oracle"] = np.where(table["y"] == 1, table["rr_top_first"], table["rr_drop_top"])
        for name, sub in table.groupby("slice"):
            m = sub.groupby("molecule")[["rr", "rr_base", "rr_new", "rr_oracle"]].mean()
            acting[name] = {"reference_mrr": float(m["rr"].mean())}
            for key, a, b in (("base", "rr_base", "rr"), ("new", "rr_new", "rr"), ("oracle", "rr_oracle", "rr"),
                              ("new_minus_base", "rr_new", "rr_base")):
                diff = (m[a] - m[b]).to_numpy()
                low, high = evaluate.paired_bootstrap_ci(diff, random_state=config.RANDOM_STATE)
                acting[name][key] = {"mean": float(diff.mean()), "ci_low": float(low), "ci_high": float(high)}
    return {"judge": label, "groups": int(len(table)), "molecules": int(table["molecule"].nunique()), "y_rate": float(y.mean()),
            "zone_wrong": int(((y == 0) & in_zone).sum()), "acting": acting,
            "auc_base": float(roc_auc_score(y, table["p_base"])), "auc_new": float(roc_auc_score(y, table["p_new"])),
            "zone": zone, "single_feature_auc": single, "by_slice_in_zone": table[in_zone].groupby("slice")["y"].agg(["size", "mean"]).to_dict("index"),
            "passes": bool(zone["diff"] >= PASS and zone["ci_low"] > 0)}


def analyse(log) -> None:
    groups, pairs = pd.read_parquet(OUT / "groups.parquet"), pd.read_parquet(OUT / "pairs.parquet")
    emb, index = np.load(OUT / "embeddings.npy"), pd.read_parquet(OUT / "embedding_index.parquet")
    row_of = dict(zip(index["position"], range(len(index))))
    unit = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    q, r = pairs["q"].map(row_of).to_numpy(), pairs["r"].map(row_of).to_numpy()
    pairs["ms"] = np.einsum("ij,ij->i", unit[q], unit[r])
    log(f"{len(pairs):,} pairs scored; comparator score quantiles {pairs['ms'].quantile([0.05, 0.5, 0.95]).round(3).tolist()}; "
        f"correlation with the entropy similarity {np.corrcoef(pairs['ms'], pairs['ent'])[0, 1]:.3f}")

    feats = groups.merge(group_features(pairs), on=["slice", "group"], validate="one_to_one")
    old = pd.read_parquet(P / "libmatch" / "groups.parquet")
    report_a = old.merge(feats[["slice", "group", *MS]], on=["slice", "group"], validate="one_to_one")
    tims = feats[feats["slice"].isin(["T1", "E2"])]
    cross = group_features(pairs[(pairs["r_tims"] == 0) & pairs["slice"].isin(["T1", "E2"])])
    tims_cross = groups.merge(cross, on=["slice", "group"], validate="one_to_one")
    results = [judge(report_a, BASE, "report A (current features)"),
               judge(tims, ["lib_max"], "test instrument (library score alone)"),
               judge(tims_cross, ["lib_max"], "test instrument, non-timsTOF references only")]
    feats.to_parquet(OUT / "features.parquet", index=False)
    summary = {"judges": results, "passes": bool(results[0]["passes"] and results[1]["passes"]),
               "pairs": int(len(pairs)), "groups_by_slice": feats.groupby("slice")["y"].agg(["size", "mean"]).to_dict("index")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    for res in results:
        z = res["zone"]
        log(f"{res['judge']}: {res['groups']:,} groups, {res['molecules']:,} molecules; AUC all {res['auc_base']:.3f} -> "
            f"{res['auc_new']:.3f}; zone n {z['n']} (right {z['y_rate']:.0%}): library score {z['auc_lib']:.3f}, base "
            f"{z['auc_base']:.3f}, with the comparator {z['auc_new']:.3f}; difference {z['diff']:+.3f} "
            f"[{z['ci_low']:+.3f}, {z['ci_high']:+.3f}] -> {'PASSES' if res['passes'] else 'does NOT pass'}")
        print(pd.DataFrame(res["single_feature_auc"]).T.round(3).to_string())
        print("  zone composition:", res["by_slice_in_zone"], "| look-alike cases in the zone:", res["zone_wrong"])
        for name, a in res["acting"].items():
            print(f"  acting on {name}: current features {a['base']['mean']:+.4f}, with the comparator {a['new']['mean']:+.4f}, "
                  f"oracle {a['oracle']['mean']:+.4f}; comparator minus current {a['new_minus_base']['mean']:+.4f} "
                  f"[{a['new_minus_base']['ci_low']:+.4f}, {a['new_minus_base']['ci_high']:+.4f}]")
    log(f"premise (both report A and the test instrument must pass): {'PASSES' if summary['passes'] else 'does NOT pass'}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("pairs", "analyse"))
    args = parser.parse_args(argv)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)  # noqa: E731
    (make_pairs if args.step == "pairs" else analyse)(log)


if __name__ == "__main__":
    main()
