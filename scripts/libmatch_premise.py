"""Library-confusion premise (sheet docs/research/2026-10-08-library-confusion-premise-sheet.md): is "the best library
candidate is the right molecule" better decided with peak-level comparisons of the query spectra against that
candidate's reference spectra than with the entropy similarity alone? Report A, Class 1 (A1) and Class 2 (A2) pooled,
CPU only, no model beyond a small classifier.

Per (molecule, draw) group of the ranker tables: the candidate with the best library score, y = it is the truth, the
features the ranker already has for it, and new pair features from the query spectra and its reference spectra (the
same rows and cleaning as Channel 1; the recomputed entropy similarity must reproduce the table's `lib`). Two small
classifiers (current features / current + new), 5 folds by molecule; the sheet's rule reads the AUC inside the
library-score zone [0.5, 0.8).

    python scripts/libmatch_premise.py

The new features are split in SPECTRAL (peak-level evidence) and COUNTS (how many reference spectra / libraries the
candidate has, a prior and not spectral evidence); `refcount_transfer.csv` checks the count effect in other cohorts.

Writes data/processed/libmatch/{groups.parquet, summary.json, refcount_transfer.csv} for notebook 18.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import channel2, config, data, features, fpnet_data, ranker, ranker_data, similarity, simlib  # noqa: E402
from src import pool as pool_mod  # noqa: E402
from build_ranker_dataset import SPEC_COLS  # noqa: E402
from iceberg_ranker_posthoc import query_draws  # noqa: E402
from isdb_ranker_posthoc import aligned  # noqa: E402

P = config.DATA_PROCESSED_DIR
OOF = P / "ranker_gfi" / "results_with_ra_ctrl_rb" / "oof_rows_report_a.parquet"
OUT = P / "libmatch"
PPM, TOL, ISDB_U = 8.5, 0.01, 0.25
ZONE = (0.5, 0.8)
BASE = ["lib", "lib_mean", "lib_top3", "lib_nspec", "lib_same_adduct", "lib_gap", "fp_z", "fp_rank", "frag_z", "frag_rank",
        "analog_z", "analog_rank", "agree_lib", "agree_analog", "n_candidates", "n_spectra", "target_mass",
        "best_analog_tanimoto", "max_analog_sim", "isdb_z_top", "lib_second"]
PAIR = ["ent", "cos", "q_expl", "r_expl", "q_top5", "r_top5", "q_maxun", "r_maxun", "q_expl_heavy", "r_expl_heavy", "n_q",
        "n_r", "n_match", "de", "same_adduct", "r_tims"]
COUNTS = ["n_ref", "n_ref_libs", "ref_consistency"]  # how much reference material the candidate has: not spectral evidence
SPECTRAL = [f"b_{name}" for name in PAIR if name != "ent"] + ["q_consistency", "lib_min", "expl_min", "top5_min"]
NEW = SPECTRAL + COUNTS


def prepared(rows: pd.DataFrame) -> dict:
    """{row position: spectrum dict} with the Channel-1 cleaning (entropy-weighted) and the plain probabilities."""
    mass = features.neutral_mass(rows["precursor_mz"].to_numpy(), rows["adduct"].to_numpy())
    out = {}
    for (pos, row), m in zip(rows.iterrows(), mass):
        if np.isnan(m):
            continue
        weighted = similarity.clean_spectrum(row["ms2_mzs"], row["ms2_normalized_intensities"], precursor_mz=row["precursor_mz"])
        plain = similarity.clean_spectrum(row["ms2_mzs"], row["ms2_normalized_intensities"], precursor_mz=row["precursor_mz"],
                                          entropy_weight=False)
        if not len(weighted[0]):
            continue
        energy = row["collision_energy_ev"]
        energy = float(np.mean(energy)) if energy is not None and len(energy) else np.nan
        out[pos] = {"mass": float(m), "w": weighted, "mz": plain[0], "p": plain[1], "precursor": float(row["precursor_mz"]),
                    "adduct": row["adduct"], "energy": energy, "tims": "tims" in str(row["instrument_type"]).lower(),
                    "lib": row.get("ingest_lib")}
    return out


def matched_mask(mz: np.ndarray, other: np.ndarray) -> np.ndarray:
    """Which peaks of `mz` have a peak of `other` within TOL (both ascending)."""
    if not len(other):
        return np.zeros(len(mz), dtype=bool)
    right = np.clip(np.searchsorted(other, mz), 0, len(other) - 1)
    left = np.clip(right - 1, 0, len(other) - 1)
    return np.minimum(np.abs(other[right] - mz), np.abs(other[left] - mz)) <= TOL


def side(mz, p, hit, precursor) -> tuple:
    """(explained share, share of the 5 largest peaks matched, largest unmatched peak / base peak, explained share of
    the peaks at or above half the precursor m/z; NaN without such peaks)."""
    top = np.argsort(-p)[:5]
    heavy = mz >= 0.5 * precursor
    return (float(p[hit].sum()), float(hit[top].mean()), float(p[~hit].max() / p.max()) if (~hit).any() else 0.0,
            float(p[hit & heavy].sum() / p[heavy].sum()) if heavy.any() else np.nan)


def pair_features(q: dict, r: dict) -> dict:
    hit_q, hit_r = matched_mask(q["mz"], r["mz"]), matched_mask(r["mz"], q["mz"])
    q_side, r_side = side(q["mz"], q["p"], hit_q, q["precursor"]), side(r["mz"], r["p"], hit_r, r["precursor"])
    cos = 0.0
    if hit_q.any():
        nearest = np.clip(np.searchsorted(r["mz"], q["mz"][hit_q]), 0, len(r["mz"]) - 1)
        left = np.clip(nearest - 1, 0, len(r["mz"]) - 1)
        nearest = np.where(np.abs(r["mz"][left] - q["mz"][hit_q]) < np.abs(r["mz"][nearest] - q["mz"][hit_q]), left, nearest)
        cos = float(np.sqrt(q["p"][hit_q] * r["p"][nearest]).sum())  # sqrt intensities, unit norm on both sides
    return {"ent": similarity.entropy_similarity(*q["w"], *r["w"], TOL), "cos": cos,
            "q_expl": q_side[0], "r_expl": r_side[0], "q_top5": q_side[1], "r_top5": r_side[1], "q_maxun": q_side[2],
            "r_maxun": r_side[2], "q_expl_heavy": q_side[3], "r_expl_heavy": r_side[3], "n_q": len(q["mz"]),
            "n_r": len(r["mz"]), "n_match": int(hit_q.sum()), "de": abs(q["energy"] - r["energy"]),
            "same_adduct": float(q["adduct"] == r["adduct"]), "r_tims": float(r["tims"])}


def reference_masks(meta: pd.DataFrame, cohorts: dict, pool) -> tuple:
    """(A2 reference mask, A1 reference mask) over `meta`, the reference sets of `build_ranker_dataset.py`."""
    present = set(meta["inchikey14"])
    sets = {name: [k for k in cohorts[name] if k in present] for name in ("tuning", "report_b", "report_a")}
    sets["internal_val_np"] = ranker_data.internal_val_np(meta, cohorts["internal_val"], pool)
    held = set().union(*map(set, sets.values()))
    pairs = set()
    for cohort in ("tuning", "report_a", "internal_val_np"):
        assignment = ranker_data.class1_assignment(meta, sets[cohort], ranker_data.QUERY_LIBS[cohort])
        pairs |= {f"{key}|{lib}" for key, lib in assignment.items()}
    query_rows = (meta["inchikey14"] + "|" + meta["ingest_lib"]).isin(pairs).to_numpy()
    return ~meta["inchikey14"].isin(held).to_numpy(), ~query_rows, sets["report_a"]


def group_rows(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """One row per group: the best library candidate, y, the current features and the RR under three orders."""
    score, isdb = frame["score"].to_numpy(np.float64), frame["isdb_sim"].to_numpy(np.float64)
    rows, start = [], 0
    for size in ranker.group_sizes(frame["group"].to_numpy()):
        part = frame.iloc[start:start + size]
        lib = part["lib"].to_numpy(np.float64)
        z_isdb = simlib.zscore(isdb[start:start + size])
        order = ranker.order_candidates_free(channel2.standardize(score[start:start + size]) + ISDB_U * z_isdb,
                                             part["mass_error_da"].to_numpy(np.float64))
        truth, top = int(np.flatnonzero(part["label"].to_numpy() == 1)[0]), int(np.argmax(lib))
        rank_truth, rank_top = int(np.flatnonzero(order == truth)[0]) + 1, int(np.flatnonzero(order == top)[0]) + 1
        rr = lambda rank: 1.0 / rank if rank <= config.TOPN else 0.0  # noqa: E731
        row = {"slice": name, "group": int(part["group"].iloc[0]), "molecule": part["molecule"].iloc[0],
               "draw": int(part["draw"].iloc[0]), "top": part["candidate"].iloc[top], "lib_max": float(lib.max()),
               "y": int(top == truth and lib.max() > 0), "rr": rr(rank_truth),
               "rr_drop_top": rr(rank_truth) if top == truth else rr(rank_truth - int(rank_top < rank_truth)),
               "rr_top_first": 1.0 if top == truth else rr(rank_truth + int(rank_top > rank_truth)),
               "ref_picks_top": int(rank_top == 1), "isdb_z_top": float(z_isdb[top]),
               "lib_second": float(np.sort(lib)[-2]) if size > 1 else 0.0}
        row.update({f: float(part[f].iloc[top]) for f in BASE if f not in row})
        rows.append(row)
        start += size
    return pd.DataFrame(rows)


def add_pair_features(groups: pd.DataFrame, queries: dict, references: dict, by_key: dict) -> tuple:
    """New features per group; also the largest gap between the recomputed and the stored library score."""
    cache, out, worst = {}, [], 0.0
    for row in groups.itertuples():
        q_rows = [pos for pos in queries[(row.molecule, row.draw)].index if pos in QUERY_SPECTRA]
        per_q, per_r, best, best_feat = {}, {}, -1.0, None
        for qp in q_rows:
            q = QUERY_SPECTRA[qp]
            for rp in by_key.get(row.top, ()):
                r = references[rp]
                if abs(r["mass"] - q["mass"]) > q["mass"] * PPM / 1e6:
                    continue
                feat = cache.get((qp, rp))
                if feat is None:
                    feat = cache[(qp, rp)] = pair_features(q, r)
                per_q.setdefault(qp, []).append(feat)
                per_r[rp] = max(per_r.get(rp, 0.0), feat["ent"])
                if feat["ent"] > best:
                    best, best_feat = feat["ent"], feat
        new = dict.fromkeys(NEW, np.nan)
        if best_feat is not None:
            worst = max(worst, abs(best - row.lib_max))
            new.update({f"b_{k}": v for k, v in best_feat.items() if k != "ent"})
            best_per_q = [max(f["ent"] for f in feats) for feats in per_q.values()]
            new.update(n_ref=len(per_r), n_ref_libs=len({references[rp]["lib"] for rp in per_r}),
                       ref_consistency=float(np.mean([v >= 0.7 * best for v in per_r.values()])),
                       q_consistency=float(np.mean(best_per_q) / best) if best > 0 else np.nan, lib_min=float(min(best_per_q)),
                       expl_min=float(min(max(f["q_expl"] for f in feats) for feats in per_q.values())),
                       top5_min=float(min(max(f["q_top5"] for f in feats) for feats in per_q.values())))
        out.append(new)
    return pd.concat([groups.reset_index(drop=True), pd.DataFrame(out)], axis=1), worst


def oof_probability(table: pd.DataFrame, columns: list) -> np.ndarray:
    x, y = table[columns].to_numpy(np.float64), table["y"].to_numpy()
    codes = table["molecule"].astype("category").cat.codes.to_numpy()
    out = np.zeros(len(table))
    for train, test in GroupKFold(5).split(x, y, groups=codes):
        model = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, random_state=0)
        out[test] = model.fit(x[train], y[train]).predict_proba(x[test])[:, 1]
    return out


def zone_auc_difference(table: pd.DataFrame, column: str = "p_new", n_boot: int = 2000) -> dict:
    """AUC(`column`) - AUC(base) inside ZONE, with a molecule-level bootstrap CI."""
    zone = table[(table["lib_max"] >= ZONE[0]) & (table["lib_max"] < ZONE[1])]
    by_molecule = zone.groupby("molecule").indices  # positions inside `zone`
    y, base, new = zone["y"].to_numpy(), zone["p_base"].to_numpy(), zone[column].to_numpy()
    molecules, rng, diffs = list(by_molecule), np.random.default_rng(config.RANDOM_STATE), []
    for _ in range(n_boot):
        idx = np.concatenate([by_molecule[m] for m in rng.choice(molecules, len(molecules))])
        if 0 < y[idx].sum() < len(idx):
            diffs.append(roc_auc_score(y[idx], new[idx]) - roc_auc_score(y[idx], base[idx]))
    return {"n": int(len(zone)), "y_rate": float(y.mean()), "auc_lib": float(roc_auc_score(y, zone["lib_max"])),
            "auc_base": float(roc_auc_score(y, base)), "auc_new": float(roc_auc_score(y, new)),
            "diff": float(roc_auc_score(y, new) - roc_auc_score(y, base)),
            "ci_low": float(np.percentile(diffs, 2.5)), "ci_high": float(np.percentile(diffs, 97.5))}


def reference_count_transfer(meta: pd.DataFrame, mass: np.ndarray, ref_c2: np.ndarray, ref_c1: np.ndarray) -> pd.DataFrame:
    """Per cohort (Class-1 + Class-2 tables pooled): AUC of the library score and of the number of reference libraries
    of the best library candidate for y. Shows whether the reference-count effect exists outside report A."""
    counts = {}
    for cls, mask in (("c2", ref_c2), ("c1", ref_c1)):
        sub = meta.loc[mask & ~np.isnan(mass), ["inchikey14", "ingest_lib"]]
        counts[cls] = (sub.groupby("inchikey14").size(), sub.groupby("inchikey14")["ingest_lib"].nunique())
    out = []
    for cohort in ("report_a", "tuning", "internal_val_np"):
        rows = []
        for cls, directory in (("c2", P / "ranker_gfi"), ("c1", P / "ranker_gfi_c1")):
            frame = pd.read_parquet(directory / f"{cohort}.parquet", columns=["group", "candidate", "lib", "label"])
            lib, label, cand = frame["lib"].to_numpy(), frame["label"].to_numpy(), frame["candidate"].to_numpy()
            start = 0
            for size in ranker.group_sizes(frame["group"].to_numpy()):
                top = start + int(np.argmax(lib[start:start + size]))
                if lib[top] > 0:
                    rows.append((float(lib[top]), int(label[top] == 1), int(counts[cls][0].get(cand[top], 0)),
                                 int(counts[cls][1].get(cand[top], 0))))
                start += size
        t = pd.DataFrame(rows, columns=["lib_max", "y", "n_ref", "n_ref_libs"])
        zone = t[(t["lib_max"] >= ZONE[0]) & (t["lib_max"] < ZONE[1])]
        out.append({"cohort": cohort, "groups": len(t), "y_rate": t["y"].mean(),
                    "median_libs_right": t.loc[t["y"] == 1, "n_ref_libs"].median(),
                    "median_libs_wrong": t.loc[t["y"] == 0, "n_ref_libs"].median(),
                    "median_refs_right": t.loc[t["y"] == 1, "n_ref"].median(),
                    "median_refs_wrong": t.loc[t["y"] == 0, "n_ref"].median(),
                    "auc_lib": roc_auc_score(t["y"], t["lib_max"]), "auc_n_ref_libs": roc_auc_score(t["y"], t["n_ref_libs"]),
                    "zone_auc_lib": roc_auc_score(zone["y"], zone["lib_max"]),
                    "zone_auc_n_ref_libs": roc_auc_score(zone["y"], zone["n_ref_libs"])})
    return pd.DataFrame(out)


QUERY_SPECTRA: dict = {}


def main():
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)  # noqa: E731
    OUT.mkdir(parents=True, exist_ok=True)
    saved = pd.read_parquet(OOF)
    meta = data.load_metadata(config.TRAIN_PARQUET)
    mass = features.neutral_mass(meta["precursor_mz"].to_numpy(), meta["adduct"].to_numpy())
    ref_a2, ref_a1, keys_a = reference_masks(meta, fpnet_data.load_cohorts(), pool_mod.load_pool())
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()

    parts = []
    for name, class1, directory, regime, ref_mask in (("A2", False, P / "ranker_gfi", "class2_report_a", ref_a2),
                                                      ("A1", True, P / "ranker_gfi_c1", "class1_report_a", ref_a1)):
        frame = aligned(saved[saved["regime"] == regime], pd.read_parquet(directory / "report_a.parquet"), name)
        groups = group_rows(frame, name)
        groups = groups[groups["lib_max"] > 0]
        queries = query_draws(meta, keys_a, "report_a", class1, counts)
        QUERY_SPECTRA.clear()
        QUERY_SPECTRA.update(prepared(pd.concat(queries.values()).pipe(lambda d: d[~d.index.duplicated()])))
        ref_rows = meta.index[ref_mask & meta["inchikey14"].isin(set(groups["top"])).to_numpy() & ~np.isnan(mass)]
        ref_df = data.load_rows_by_position(config.TRAIN_PARQUET, ref_rows, columns=[*SPEC_COLS, "ingest_lib"])
        references = prepared(ref_df)
        by_key = {key: idx.tolist() for key, idx in ref_df[ref_df.index.isin(list(references))].groupby("inchikey14").groups.items()}
        groups, worst = add_pair_features(groups, queries, references, by_key)
        missing = int(groups["b_cos"].isna().sum())
        log(f"{name}: {len(groups):,} groups with a library candidate, {len(references):,} reference spectra of "
            f"{len(by_key):,} structures; recomputed library score differs from the table by at most {worst:.2g}; "
            f"groups without a recomputed pair: {missing}")
        if worst > 1e-4 or missing:
            raise ValueError(f"{name}: the rebuilt spectra do not reproduce the table's library score")
        parts.append(groups)

    transfer = reference_count_transfer(meta, mass, ref_a2, ref_a1)
    transfer.to_csv(OUT / "refcount_transfer.csv", index=False)
    table = pd.concat(parts, ignore_index=True)
    table["p_base"] = oof_probability(table, BASE)
    table["p_new"] = oof_probability(table, BASE + NEW)
    table["p_spectral"] = oof_probability(table, BASE + SPECTRAL)  # without the reference-count variables
    table["p_counts"] = oof_probability(table, BASE + COUNTS)
    for tag in ("base", "new", "spectral", "counts"):
        table[f"rr_{tag}"] = np.where(table[f"p_{tag}"] >= 0.5, table["rr_top_first"], table["rr_drop_top"])
    table["rr_oracle"] = np.where(table["y"] == 1, table["rr_top_first"], table["rr_drop_top"])
    table.to_parquet(OUT / "groups.parquet", index=False)

    y = table["y"].to_numpy()
    zone = zone_auc_difference(table)
    zone_spectral, zone_counts = zone_auc_difference(table, "p_spectral"), zone_auc_difference(table, "p_counts")
    single = {}
    for column in ["lib_max", *NEW]:
        values = table[column].to_numpy(np.float64)
        ok = ~np.isnan(values)
        in_zone = ok & (table["lib_max"] >= ZONE[0]).to_numpy() & (table["lib_max"] < ZONE[1]).to_numpy()
        single[column] = {"auc": float(roc_auc_score(y[ok], values[ok])), "auc_zone": float(roc_auc_score(y[in_zone], values[in_zone]))}
    acting = table.groupby("slice")[["rr", "rr_base", "rr_spectral", "rr_counts", "rr_new", "rr_oracle"]].mean().round(4).to_dict("index")
    summary = {"groups": int(len(table)), "y_rate": float(y.mean()),
               "auc": {"lib": float(roc_auc_score(y, table["lib_max"])), "base": float(roc_auc_score(y, table["p_base"])),
                       "new": float(roc_auc_score(y, table["p_new"])), "spectral": float(roc_auc_score(y, table["p_spectral"])),
                       "counts": float(roc_auc_score(y, table["p_counts"]))},
               "zone": zone, "zone_spectral": zone_spectral, "zone_counts": zone_counts, "single_feature_auc": single,
               "acting": acting, "passes": bool(zone["diff"] >= 0.03 and zone["ci_low"] > 0),
               "passes_spectral_only": bool(zone_spectral["diff"] >= 0.03 and zone_spectral["ci_low"] > 0)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    log(f"AUC all groups: library score {summary['auc']['lib']:.3f}, current features {summary['auc']['base']:.3f}, "
        f"current + spectral {summary['auc']['spectral']:.3f}, current + counts {summary['auc']['counts']:.3f}, "
        f"current + all new {summary['auc']['new']:.3f}")
    log(f"zone [{ZONE[0]}, {ZONE[1]}): n {zone['n']}, library score {zone['auc_lib']:.3f}, current {zone['auc_base']:.3f}")
    for label, z in (("all new", zone), ("spectral only", zone_spectral), ("counts only", zone_counts)):
        log(f"  current + {label}: {z['auc_new']:.3f}; difference {z['diff']:+.3f} [{z['ci_low']:+.3f}, {z['ci_high']:+.3f}]")
    print(pd.DataFrame(single).T.round(3).sort_values("auc_zone", ascending=False).to_string())
    print(pd.DataFrame(acting).T.to_string())
    log(f"premise (zone AUC +0.03 with CI > 0): all new {'PASSES' if summary['passes'] else 'does NOT pass'}; "
        f"spectral only {'PASSES' if summary['passes_spectral_only'] else 'does NOT pass'}")
    refs = table.groupby(["slice", "y"])[["n_ref", "n_ref_libs"]].median()
    print("median reference spectra / libraries of the best library candidate:")
    print(refs.to_string())
    print("reference-count effect by cohort (Class 1 + Class 2 pooled):")
    print(transfer.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
