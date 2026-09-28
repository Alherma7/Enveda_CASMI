"""Builds the ranker training/evaluation table (sub-project C spec, Section 4.3). Run by the user:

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
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import (analogs, candidates, channel1, channel2, class2eval, config, data, features, fpnet,  # noqa: E402
                 fpnet_data, ranker_data)
from src import pool as pool_mod  # noqa: E402

SPEC_COLS = ["inchikey14", "precursor_mz", "adduct", "instrument_type", "ionization_mode", "collision_energy_ev",
             "ms2_mzs", "ms2_normalized_intensities"]
VIEWS = [(ROOT / "models/fpnet/s_ctr_aug/best.pt", "single"), (ROOT / "models/fpnet/m_ctr_aug/best.pt", "merged")]
COHORT_ORDER = ("tuning", "report_b", "report_a", "internal_val_np")


def molecule_z(models, q):
    per_view = [fpnet.molecule_logits(model, q, view) for model, view in models]
    out = {}
    for key in per_view[0]:
        found = [v[key] for v in per_view if v.get(key) is not None]
        out[key] = np.mean(found, axis=0) if found else None
    return out


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=config.TRAIN_PARQUET)
    parser.add_argument("--out", type=Path, default=config.DATA_PROCESSED_DIR / "ranker")
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--chunk", type=int, default=400)
    parser.add_argument("--limit", type=int, default=None, help="molecules per cohort (smoke test only)")
    args = parser.parse_args(argv)
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)  # noqa: E731
    args.out.mkdir(parents=True, exist_ok=True)
    params = channel2.SHIPPED_PARAMS

    cohorts = fpnet_data.load_cohorts()
    meta = data.load_metadata(args.train)
    present = set(meta["inchikey14"])
    pool = pool_mod.load_pool()
    fp_packed = pool_mod.load_fpnet_fingerprints(name=pool_mod.FPNET_FP_FILE)
    models = []
    for path, view in VIEWS:
        model, _bits = fpnet.load_checkpoint(path, "cpu")  # CPU = the submission kernel's device
        fpnet.check_compatible(model, fp_packed)
        models.append((model, view))
    sets = {name: [k for k in cohorts[name] if k in present] for name in ("tuning", "report_b", "report_a")}
    sets["internal_val_np"] = ranker_data.internal_val_np(meta, cohorts["internal_val"], pool)
    if args.limit:
        sets = {name: keys[:args.limit] for name, keys in sets.items()}
    fpnet_data.assert_no_leak(set(cohorts["train"]), sets)  # FPNet never trained on any of them
    held = set().union(*map(set, sets.values()))
    log({name: len(keys) for name, keys in sets.items()})

    ref_meta = meta.loc[~meta["inchikey14"].isin(held)]
    rep_df = data.load_rows_by_position(args.train, analogs.representative_rows(ref_meta), columns=SPEC_COLS)
    index = analogs.build_analog_index(rep_df, pool)
    del rep_df
    assert not any(key in held for key in index.inchikey14), "held-out structure in the analog index"
    ref_mass = features.neutral_mass(ref_meta["precursor_mz"].to_numpy(), ref_meta["adduct"].to_numpy())
    ok = ~np.isnan(ref_mass)
    ref_order = np.argsort(ref_mass[ok], kind="stable")
    ref_labels, ref_sorted = ref_meta.index[ok][ref_order], ref_mass[ok][ref_order]
    exclude = class2eval.pool_exclusions(held, pool)
    counts = pd.read_parquet(config.TEST_PARQUET, columns=["molecule_id"]).groupby("molecule_id").size().to_numpy()
    log(f"analog index {len(index.inchikey14):,}; reference rows {len(ref_labels):,}")

    group_rows, next_group, realized = [], 0, {}
    for cohort in COHORT_ORDER:
        keys = set(sets[cohort])
        query_pool = meta.index[meta["inchikey14"].isin(keys) & meta["ingest_lib"].isin(ranker_data.QUERY_LIBS[cohort])]
        draw_rows = [class2eval.sample_query_rows(meta, query_pool, counts, seed=d) for d in range(args.draws)]
        qm = meta.loc[query_pool]
        masses = pd.Series(features.neutral_mass(qm["precursor_mz"].to_numpy(), qm["adduct"].to_numpy()),
                           index=qm["inchikey14"].to_numpy()).groupby(level=0).median().to_dict()
        frames, spectra = [], []
        for chunk in ranker_data.mass_chunks(masses, args.chunk):
            chunk_set = set(chunk)
            rows_d = [r[meta.loc[r, "inchikey14"].isin(chunk_set).to_numpy()] for r in draw_rows]
            all_rows = pd.Index(np.unique(np.concatenate([r.to_numpy() for r in rows_d])))
            if len(all_rows) == 0:
                continue
            qdf = data.load_rows_by_position(args.train, all_rows, columns=SPEC_COLS)
            qdf["molecule_id"] = qdf["inchikey14"]
            qmass = features.neutral_mass(qdf["precursor_mz"].to_numpy(), qdf["adduct"].to_numpy())
            lib_rows = ref_labels[candidates.reachable_row_mask(ref_sorted, qmass, 8.5)]
            library = candidates.build_reference_library(
                data.load_rows_by_position(args.train, lib_rows, columns=SPEC_COLS), entropy_weight=True)
            for d, rows in enumerate(rows_d):
                q = qdf.loc[rows]
                lib_pred = channel1.predict_channel1(q, library, ppm_window=8.5, entropy_weight=True)
                leaks = class2eval.check_no_leaks(lib_pred, index, held)
                assert not leaks["lib_leaks"] and not leaks["analog_leaks"], leaks
                z = molecule_z(models, q)
                for mid, g in q.groupby("molecule_id", sort=True):
                    spectra.append(len(g))
                    ev = channel2.gather_evidence(g, pool, index, params)
                    arrays = channel2.candidate_arrays(ev, pool, index, dict(lib_pred.get(mid, [])), params,
                                                       exclude, z.get(mid), fp_packed)
                    prep = class2eval.prepare_molecules({mid: ev}, lib_pred, pool, index, exclude, z, fp_packed)
                    formula_rr = float(class2eval.channel2_rr(prep, params)[0])
                    frame = ranker_data.molecule_frame(arrays, mid, ev.target_mass, len(g), params)
                    if frame is not None:
                        assert not frame.loc[frame["label"] == 1, "gated"].any(), f"gated truth {mid}"
                        frame["group"], frame["molecule"], frame["draw"] = next_group, mid, d
                        frames.append(frame)
                    group_rows.append({"group": next_group, "cohort": cohort, "molecule": mid, "draw": d,
                                       "truth_in_candidates": frame is not None, "formula_rr": formula_rr,
                                       "n_candidates": len(arrays.keys)})
                    next_group += 1
            del library, qdf
            log(f"{cohort}: {len(chunk)} molecules done, {next_group:,} groups so far")
        table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        table.to_parquet(args.out / f"{cohort}.parquet", index=False)
        realized[cohort] = float(np.mean(spectra)) if spectra else 0.0
        log(f"{cohort}: {len(table):,} candidate rows; realized spectra/molecule {realized[cohort]:.2f}")
    groups = pd.DataFrame(group_rows)
    groups.to_parquet(args.out / "groups.parquet", index=False)
    build = {"params": str(params), "views": [str(p) for p, _ in VIEWS], "draws": args.draws, "limit": args.limit,
             "molecules": {k: len(v) for k, v in sets.items()}, "held_out": len(held),
             "reference_rows": int(len(ref_labels)), "realized_spectra_per_molecule": realized,
             "test_spectra_per_molecule": float(counts.mean()),
             "recall": groups.groupby("cohort")["truth_in_candidates"].mean().round(4).to_dict(),
             "seconds": round(time.time() - t0)}
    (args.out / "build.json").write_text(json.dumps(build, indent=1))
    log(build)


if __name__ == "__main__":
    main()
