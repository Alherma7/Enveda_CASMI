"""Builds the ranker training/evaluation table (sub-project C spec, Section 4.3). Resumable: each
chunk is written to <out>/parts and skipped on a rerun (delete <out>/parts to rebuild). Run by the user:

    python scripts/build_ranker_dataset.py                      # real run
    python scripts/build_ranker_dataset.py --train <reduced.parquet> --limit 30 --out <scratch dir>   # smoke

One reference library/analog index without any spectrum of the held-out set H (Class-2
condition for all cohorts at once); FPNet R1+R2 logits (single + merged views averaged, as the
shipped kernel) on CPU; 5 test-like query draws; features via channel2.candidate_arrays +
ranker_features (the submission's own path); `formula_rr` from the independent
class2eval.channel2_rr, the notebook-06 control."""
import argparse
import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import (analogs, candidates, channel1, channel2, class2eval, config, data, features, fpnet,  # noqa: E402
                 fpnet_data, fragments, ranker_data, ranker_features)
from src import pool as pool_mod  # noqa: E402


@lru_cache(maxsize=200_000)
def _n_bonds(smiles: str) -> int:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    return 0 if mol is None else mol.GetNumBonds()

SPEC_COLS = ["inchikey14", "precursor_mz", "adduct", "instrument_type", "ionization_mode", "collision_energy_ev",
             "ms2_mzs", "ms2_normalized_intensities"]
VIEWS = [(ROOT / "models/fpnet/s_ctr_aug/best.pt", "single"), (ROOT / "models/fpnet/m_ctr_aug/best.pt", "merged")]
COHORT_ORDER = ("tuning", "report_b", "report_a", "internal_val_np", "class1_tims", "e180", "pcl_benefit")
PART_COLUMNS = [*ranker_features.FEATURES, "label", "gated", "mass_error_da", "candidate", "group", "molecule", "draw"]
ISDB_LIBRARIES = [config.DATA_PROCESSED_DIR / "isdb" / "isdb_library.parquet",  # [M+H]+ and [M-H]-, as the kernel
                  config.DATA_PROCESSED_DIR / "isdb_ext" / "isdb_library_neg.parquet"]
GROUP_COLUMNS = ["group", "cohort", "molecule", "draw", "truth_in_candidates", "formula_rr", "n_candidates", "n_spectra",
                 "truth_lib"]


def molecule_z(models, q):
    """(mean logits per molecule, {view: logits per molecule}) -- the mean is the formula's z."""
    per_view = [fpnet.molecule_logits(model, q, view) for model, view in models]
    out = {}
    for key in per_view[0]:
        found = [v[key] for v in per_view if v.get(key) is not None]
        out[key] = np.mean(found, axis=0) if found else None
    return out, {view: logits for (_model, view), logits in zip(models, per_view)}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=config.TRAIN_PARQUET)
    parser.add_argument("--out", type=Path, default=None, help="default data/processed/ranker (class2) or ranker_c1")
    parser.add_argument("--condition", choices=("class2", "class1", "class1x", "class1_tims"), default="class2",
                        help="class1: each molecule queries from one library and keeps its other libraries' spectra; "
                             "class1x: class1 that also hides the molecule's spectra from the query's instrument "
                             "families, as on the test (sheet 2026-11-10); "
                             "class1_tims: enveda-180 (timsTOF) queries vs other-instrument references (spec 2026-10-01)")
    parser.add_argument("--libagg", action="store_true",
                        help="per-spectrum library aggregates (gate-free ranker, spec 2026-10-01)")
    parser.add_argument("--isdb", action="store_true",
                        help="add isdb_sim, the uncentred ISDB similarity per candidate (NaN = uncovered); "
                             "tables go to ranker_gfi* (second-engine sheet 2026-10-06)")
    parser.add_argument("--extra", type=Path, default=None,
                        help="directory of scripts/pubchem_join_select.py: its structures join the candidates of the "
                             "(molecule, draw) they were selected for; tables go to <default>_pj (sheet 2026-10-08)")
    parser.add_argument("--e180", action="store_true",
                        help="third local judge (plan 2026-10-12, phase 2.2): only the cohort `e180`, 500 FPNet-held-out "
                             "structures seen in enveda-180 alone, as Class 2 (own spectra hidden, the structure stays a "
                             "candidate although its pool row comes from train); tables go to <default>_e180")
    parser.add_argument("--pool-extra", type=Path, default=None,
                        help="directory of scripts/build_pubchemlite_pool.py: its structures join the pool for every "
                             "group (PubChemLite sheet 2026-11-13); exclusions unchanged; tables go to <default>_pcl")
    parser.add_argument("--pcl-benefit", action="store_true",
                        help="with --pool-extra: only the cohort `pcl_benefit` (internal_val structures of the natural-"
                             "product libraries, outside COCONUT, inside PubChemLite) as Class 2 with their truth kept "
                             "as a candidate, as if found through PubChemLite; tables go to <default>_pclb")
    parser.add_argument("--pool-tag", default="pcl",
                        help="with --pool-extra: suffix of the default output directory (<default>_<tag>, benefit "
                             "<default>_<tag>b); e.g. pclf5 for scripts/build_pcl_subset.py (sheet 2026-11-14)")
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--chunk", type=int, default=400)
    parser.add_argument("--limit", type=int, default=None, help="molecules per cohort (smoke test only)")
    parser.add_argument("--cohorts", nargs="+", default=None, choices=COHORT_ORDER,
                        help="build only these cohorts (the held-out set, hence the references, stays the same)")
    parser.add_argument("--evidence", action="store_true",
                        help="add the evidence-ranker columns (fragmentation, FPNet views; spec 2026-09-30)")
    parser.add_argument("--ev2", action="store_true",
                        help="add the second evidence block (subformula, FPNet likelihood/softmax, analog aggregates; "
                             "sheet 2026-10-20-ranker-feature-families); pass --out")
    parser.add_argument("--all-spectra", action="store_true",
                        help="query every valid spectrum of each molecule (one draw) instead of test-like counts")
    args = parser.parse_args(argv)
    class1 = args.condition in ("class1", "class1x", "class1_tims")
    if args.e180 and (class1 or args.extra):
        parser.error("--e180 is a Class-2 table of its own: not with --condition class1* or --extra")
    if args.pool_extra and args.extra:
        parser.error("--pool-extra and --extra are two different pool changes")
    if args.pcl_benefit and (not args.pool_extra or class1 or args.e180):
        parser.error("--pcl-benefit is a Class-2 table of its own and needs --pool-extra")
    if args.out is None:
        base = {"class2": "ranker", "class1": "ranker_c1", "class1x": "ranker_c1x", "class1_tims": "ranker_c1t"}[args.condition]
        prefix = "ranker_gfi" if args.isdb else "ranker_gf"
        name = ((base.replace("ranker", prefix) if args.libagg else base) + ("_pj" if args.extra else "")
                + ("_e180" if args.e180 else "") + (f"_{args.pool_tag}" if args.pool_extra else "")
                + ("b" if args.pcl_benefit else ""))
        args.out = config.DATA_PROCESSED_DIR / name
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)  # noqa: E731
    args.out.mkdir(parents=True, exist_ok=True)
    if args.pool_extra:  # finished chunks are reused on a rerun: never mix chunks built from two different pools
        stamp, built = args.out / "pool_extra.txt", args.out / "build.json"
        before = (stamp.read_text().strip() if stamp.exists() else  # tables from before the stamp: their build.json
                  json.loads(built.read_text()).get("pool_extra") if built.exists() else None)
        if before is not None and Path(before).resolve() != args.pool_extra.resolve():
            raise SystemExit(f"{args.out} holds chunks built with --pool-extra {before}")
        if before is None and any((args.out / "parts").glob("*.parquet")):
            raise SystemExit(f"{args.out} holds chunks of unknown provenance")
        stamp.write_text(str(args.pool_extra))
    params = channel2.SHIPPED_PARAMS

    cohorts = fpnet_data.load_cohorts()
    meta = data.load_metadata(args.train)
    present = set(meta["inchikey14"])
    pool = pool_mod.load_pool()
    fp_packed = pool_mod.load_fpnet_fingerprints(name=pool_mod.FPNET_FP_FILE)
    not_for_group = {}  # --extra: per (molecule, draw), the extra structures selected for other groups
    if args.extra:
        extra = pd.read_parquet(args.extra / "extra_pool.parquet")
        pool, fp_packed = ranker_data.augmented_pool(pool, fp_packed, extra, np.load(args.extra / "extra_morgan.npy"),
                                                     np.load(args.extra / "extra_fpnet.npy"))
        not_for_group = ranker_data.extra_exclusions(pd.read_parquet(args.extra / "selection.parquet"), extra["inchikey14"])
        all_extra = frozenset(extra["inchikey14"])
    base_pool = pool
    if args.pool_extra:
        extra = pd.read_parquet(args.pool_extra / "extra_pool.parquet")
        pool, fp_packed = ranker_data.augmented_pool(
            pool, fp_packed, extra[["inchikey14", "smiles", "neutral_mass", "source"]],
            np.load(args.pool_extra / "extra_morgan.npy"), np.load(args.pool_extra / "extra_fpnet.npy"))
        log(f"pool + {len(extra):,} PubChemLite structures = {len(pool.inchikey14):,}")
    isdb_library = None
    if args.isdb:
        from src import simlib

        isdb_library = simlib.load(ISDB_LIBRARIES)
    models = []
    for path, view in VIEWS:
        model, _bits = fpnet.load_checkpoint(path, "cpu")  # CPU = the submission kernel's device
        fpnet.check_compatible(model, fp_packed)
        models.append((model, view))
    sets = {name: [k for k in cohorts[name] if k in present] for name in ("tuning", "report_b", "report_a")}
    sets["internal_val_np"] = ranker_data.internal_val_np(meta, cohorts["internal_val"], pool)
    if args.e180:  # its own held-out set: everything else in train stays as reference, as on the test
        sets = {"e180": ranker_data.e180_only(meta, cohorts["internal_val"])}
    if args.pcl_benefit:  # its own held-out set, as --e180
        pcl_keys = set(pd.read_parquet(args.pool_extra / "pcl_keys.parquet")["inchikey14"])
        sets = {"pcl_benefit": ranker_data.pcl_benefit_keys(meta, cohorts["internal_val"], base_pool, pcl_keys)}
        log(f"pcl_benefit: {len(sets['pcl_benefit'])} structures (the sheet drops the cohort below 100)")
    if args.limit:
        sets = {name: keys[:args.limit] for name, keys in sets.items()}
    if args.condition == "class1_tims":
        rows = pd.read_parquet(args.train, columns=["inchikey14", "ingest_lib", "instrument_type"])
        keys = ranker_data.class1_tims_keys(rows)
        del rows
        assert not set(keys) & (set(cohorts["report_a"]) | set(cohorts["report_b"])), "report cohort in class1_tims"
        sets = {"class1_tims": keys[:args.limit] if args.limit else keys}
        # in sample for FPNet on purpose: test Class-1 molecules are FPNet training structures too (spec 3.4)
        pairs = {f"{key}|enveda-180" for key in sets["class1_tims"]}
        query_rows = (meta["inchikey14"] + "|" + meta["ingest_lib"]).isin(pairs).to_numpy()
        ref_meta = meta.loc[~query_rows]
    else:
        fpnet_data.assert_no_leak(set(cohorts["train"]), sets)  # FPNet never trained on any of them
    if args.condition in ("class1", "class1x"):
        # Class-1 condition: query from one library per molecule, keep its other libraries as
        # public references (report_b structures are single-library by definition: none)
        sets.pop("report_b")
        assignment = {c: ranker_data.class1_assignment(meta, keys, ranker_data.QUERY_LIBS[c]) for c, keys in sets.items()}
        pairs = {f"{key}|{lib}" for a in assignment.values() for key, lib in a.items()}
        query_rows = (meta["inchikey14"] + "|" + meta["ingest_lib"]).isin(pairs).to_numpy()
        hidden = query_rows
        if args.condition == "class1x":
            meta["instrument_type"] = pd.read_parquet(args.train, columns=["instrument_type"])["instrument_type"].to_numpy()
            merged = {k: lib for a in assignment.values() for k, lib in a.items()}
            kept, hidden = ranker_data.class1x_assignment(meta, merged)
            log({c: f"{sum(k in kept for k in a)}/{len(a)} keep a cross-instrument reference" for c, a in assignment.items()})
            assignment = {c: {k: lib for k, lib in a.items() if k in kept} for c, a in assignment.items()}
            pairs = {f"{key}|{lib}" for a in assignment.values() for key, lib in a.items()}
            query_rows = (meta["inchikey14"] + "|" + meta["ingest_lib"]).isin(pairs).to_numpy()
            meta = meta.drop(columns="instrument_type")
        sets = {c: sorted(a) for c, a in assignment.items()}
        ref_meta = meta.loc[~hidden]
    held = set().union(*map(set, sets.values()))
    log({name: len(keys) for name, keys in sets.items()})

    if not class1:
        ref_meta = meta.loc[~meta["inchikey14"].isin(held)]
    # batched: the 266k raw representative spectra in one piece peaked at 6.4 GB
    index = analogs.build_analog_index_from_parquet(args.train, analogs.representative_rows(ref_meta), pool)
    if not class1:
        assert not any(key in held for key in index.inchikey14), "held-out structure in the analog index"
    ref_mass = features.neutral_mass(ref_meta["precursor_mz"].to_numpy(), ref_meta["adduct"].to_numpy())
    ok = ~np.isnan(ref_mass)
    ref_order = np.argsort(ref_mass[ok], kind="stable")
    ref_labels, ref_sorted = ref_meta.index[ok][ref_order], ref_mass[ok][ref_order]
    # Class 1: truth is a known structure. e180: its structures stand for database entries without spectra
    exclude = frozenset() if class1 or args.e180 or args.pcl_benefit else class2eval.pool_exclusions(held, pool)
    if args.pool_extra and not (class1 or args.e180 or args.pcl_benefit):  # sheet 2026-11-13, B4: same truths as today
        assert exclude == class2eval.pool_exclusions(held, base_pool), "the extra rows changed the exclusions"
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
    log(f"analog index {len(index.inchikey14):,}; reference rows {len(ref_labels):,}")

    columns = (PART_COLUMNS + (list(ranker_features.EVIDENCE_FEATURES) if args.evidence else [])
               + (list(ranker_features.LIBAGG_FEATURES) if args.libagg else [])
               + (list(ranker_features.EV2_FEATURES) if args.ev2 else []) + (["isdb_sim"] if args.isdb else []))
    n_big = 0  # groups with a candidate too large for two-cut fragments (one-cut only; Review Focus)
    parts_dir = args.out / "parts"
    parts_dir.mkdir(exist_ok=True)
    realized = {}
    run_cohorts = [c for c in COHORT_ORDER if c in sets and (args.cohorts is None or c in args.cohorts)]
    for cohort in run_cohorts:
        keys = set(sets[cohort])
        if class1:
            query_pool = meta.index[query_rows & meta["inchikey14"].isin(keys).to_numpy()]
        else:
            query_pool = meta.index[meta["inchikey14"].isin(keys) & meta["ingest_lib"].isin(ranker_data.QUERY_LIBS[cohort])]
        draw_rows = ([class2eval.sample_query_rows(meta, query_pool, None, seed=0)] if args.all_spectra else
                     [class2eval.sample_query_rows(meta, query_pool, counts, seed=d) for d in range(args.draws)])
        qm = meta.loc[query_pool]
        masses = pd.Series(features.neutral_mass(qm["precursor_mz"].to_numpy(), qm["adduct"].to_numpy()),
                           index=qm["inchikey14"].to_numpy()).groupby(level=0).median().to_dict()
        chunks = ranker_data.mass_chunks(masses, args.chunk)
        for c, chunk in enumerate(chunks):
            frame_path = parts_dir / f"{cohort}_{c:03d}.parquet"
            groups_path = parts_dir / f"{cohort}_{c:03d}_groups.parquet"
            if frame_path.exists() and groups_path.exists():  # resumable: finished chunks are skipped
                log(f"{cohort}: chunk {c + 1}/{len(chunks)} already on disk, skipped")
                continue
            chunk_set = set(chunk)
            rows_d = [r[meta.loc[r, "inchikey14"].isin(chunk_set).to_numpy()] for r in draw_rows]
            all_rows = pd.Index(np.unique(np.concatenate([r.to_numpy() for r in rows_d])))
            frames, group_rows = [], []
            if len(all_rows):
                qdf = data.load_rows_by_position(args.train, all_rows, columns=SPEC_COLS)
                qdf["molecule_id"] = qdf["inchikey14"]
                qmass = features.neutral_mass(qdf["precursor_mz"].to_numpy(), qdf["adduct"].to_numpy())
                lib_rows = ref_labels[candidates.reachable_row_mask(ref_sorted, qmass, 8.5)]
                library = candidates.build_reference_library(
                    data.load_rows_by_position(args.train, lib_rows, columns=SPEC_COLS), entropy_weight=True)
                for d, rows in enumerate(rows_d):
                    q = qdf.loc[rows]
                    if args.libagg:
                        details = channel1.predict_channel1_detail(q, library, ppm_window=8.5)
                        lib_pred = channel1.detail_to_predictions(details)
                    else:
                        details = {}
                        lib_pred = channel1.predict_channel1(q, library, ppm_window=8.5, entropy_weight=True)
                    if not class1:
                        leaks = class2eval.check_no_leaks(lib_pred, index, held)
                        assert not leaks["lib_leaks"] and not leaks["analog_leaks"], leaks
                    z, z_views = molecule_z(models, q)
                    for mid, g in q.groupby("molecule_id", sort=True):
                        ev = channel2.gather_evidence(g, pool, index, params)
                        group_exclude = exclude | not_for_group.get((mid, d), all_extra) if args.extra else exclude
                        arrays = channel2.candidate_arrays(ev, pool, index, dict(lib_pred.get(mid, [])), params,
                                                           group_exclude, z.get(mid), fp_packed,
                                                           z_views={v: lg.get(mid) for v, lg in z_views.items()},
                                                           query_rows=g, with_evidence=args.evidence,
                                                           lib_detail=details.get(mid), with_libagg=args.libagg,
                                                           with_ev2=args.ev2)
                        if args.evidence:
                            n_big += int(any(_n_bonds(pool.smiles[pool.row_of[k]]) > fragments.MAX_BONDS_FOR_PAIRS
                                             for k in arrays.keys))
                        prep = class2eval.prepare_molecules({mid: ev}, lib_pred, pool, index, group_exclude, z, fp_packed)
                        formula_rr = float(class2eval.channel2_rr(prep, params)[0])
                        frame = ranker_data.molecule_frame(arrays, mid, ev.target_mass, len(g), params)
                        local = len(group_rows)
                        truth_lib = float(arrays.lib[arrays.keys == mid].max()) if (arrays.keys == mid).any() else 0.0
                        if frame is not None:
                            if isdb_library is not None:
                                frame["isdb_sim"] = isdb_library.max_similarities(arrays.keys, isdb_library.queries(g))
                            if not class1:
                                assert not frame.loc[frame["label"] == 1, "gated"].any(), f"gated truth {mid}"
                            frame["group"], frame["molecule"], frame["draw"] = local, mid, d
                            frames.append(frame)
                        group_rows.append({"group": local, "cohort": cohort, "molecule": mid, "draw": d,
                                           "truth_in_candidates": frame is not None, "formula_rr": formula_rr,
                                           "n_candidates": len(arrays.keys), "n_spectra": len(g),
                                           "truth_lib": truth_lib})
                del library, qdf
            frame_part = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns)
            frame_part.to_parquet(frame_path, index=False)
            pd.DataFrame(group_rows, columns=GROUP_COLUMNS).to_parquet(groups_path, index=False)
            log(f"{cohort}: chunk {c + 1}/{len(chunks)} written ({len(chunk)} molecules, {len(group_rows):,} groups)"
                + (f"; groups with a > {fragments.MAX_BONDS_FOR_PAIRS}-bond candidate so far: {n_big}" if args.evidence else ""))

    # assemble: global group ids in COHORT_ORDER, one frame file per cohort, one groups file
    all_groups, offset = [], 0
    for cohort in run_cohorts:
        names = sorted(p.name for p in parts_dir.glob(f"{cohort}_[0-9][0-9][0-9].parquet"))
        parts = [(pd.read_parquet(parts_dir / n), pd.read_parquet(parts_dir / n.replace(".parquet", "_groups.parquet")))
                 for n in names]
        table, cohort_groups = ranker_data.combine_parts(parts)
        if table is None:
            table, cohort_groups = pd.DataFrame(columns=columns), pd.DataFrame(columns=GROUP_COLUMNS)
        table["group"] = table["group"].astype(np.int64) + offset
        cohort_groups["group"] = cohort_groups["group"].astype(np.int64) + offset
        offset += len(cohort_groups)
        table.to_parquet(args.out / f"{cohort}.parquet", index=False)
        all_groups.append(cohort_groups)
        realized[cohort] = float(cohort_groups["n_spectra"].mean()) if len(cohort_groups) else 0.0
        log(f"{cohort}: {len(table):,} candidate rows; realized spectra/molecule {realized[cohort]:.2f}")
        del table, parts
    groups = pd.concat(all_groups, ignore_index=True)
    groups.to_parquet(args.out / "groups.parquet", index=False)
    build = {"params": str(params), "views": [str(p) for p, _ in VIEWS], "draws": 1 if args.all_spectra else args.draws, "limit": args.limit,
             "all_spectra": args.all_spectra, "cohorts": run_cohorts, "evidence": args.evidence,
             "groups_one_cut_only": n_big,
             "molecules": {k: len(v) for k, v in sets.items()}, "held_out": len(held),
             "reference_rows": int(len(ref_labels)), "realized_spectra_per_molecule": realized,
             "test_spectra_per_molecule": float(counts.mean()),
             "condition": args.condition, "libagg": args.libagg, "isdb": args.isdb, "ev2": args.ev2, "e180": args.e180,
             "extra": None if args.extra is None else str(args.extra),
             "pool_extra": None if args.pool_extra is None else str(args.pool_extra), "pcl_benefit": args.pcl_benefit,
             "pool_size": int(len(pool.inchikey14)),
             "truth_lib_median": groups.groupby("cohort")["truth_lib"].median().round(4).to_dict(),
             "recall": groups.groupby("cohort")["truth_in_candidates"].mean().round(4).to_dict(),
             "truth_lib_positive": groups.groupby("cohort")["truth_lib"].apply(lambda x: (x > 0).mean()).round(4).to_dict(),
             "truth_gated": groups.groupby("cohort")["truth_lib"].apply(lambda x: (x >= params.gate_tau).mean()).round(4).to_dict(),
             "seconds": round(time.time() - t0)}
    (args.out / "build.json").write_text(json.dumps(build, indent=1))
    log(build)


if __name__ == "__main__":
    main()
