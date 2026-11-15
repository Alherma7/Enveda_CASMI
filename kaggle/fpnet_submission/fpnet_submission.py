"""Kaggle submission notebook: Channel 1 + Channel 2 + FPNet (sub-project B) + trained ranker (sub-project C)
+ MIST view (spec 2026-09-28-mist-view-design.md).

Runs offline. The project's `src/` package comes from the private
`alherma7/casmi2026-src` dataset (FPNet weights: private `alherma7/casmi2026-fpnet`) (see kaggle/README.md); all the logic lives in
`src/submission.py`, which is unit-tested in the repo.
"""
import dataclasses
import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

T_START = time.time()
# FRIGID stage (docs/research/2026-10-22-frigid-submission-feasibility-sheet.md, step 2): on only when the offline FRIGID
# environment (kernel alherma7/casmi2026-frigid-env) is mounted, i.e. in kaggle/frigid_submission/ (GPU); the CPU kernel
# of this folder never runs it. The v43 part then runs on the CPU exactly as in the CPU kernel (FPNet on CUDA uses fp16
# autocast and would give other lists); only the FRIGID subprocess gets the GPU back.
FRIGID = bool(glob.glob("/kaggle/input/**/frigid_env_marker.txt", recursive=True))
if FRIGID:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""


def find_one(pattern: str) -> Path:
    matches = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not matches:
        raise FileNotFoundError(pattern)
    return Path(matches[0])


# Rebuild the `src` package under /tmp, whatever folder layout the dataset mounts with.
package_root = Path("/tmp/casmi_pkg")
package_dir = package_root / "src"
package_dir.mkdir(parents=True, exist_ok=True)
for source_file in find_one("submission.py").parent.glob("*.py"):
    shutil.copy(source_file, package_dir / source_file.name)
(package_dir / "__init__.py").touch()
sys.path.insert(0, str(package_root))

from src import channel2, submission  # noqa: E402

# Which FPNet weights to submit. The shipped configuration is R1+R2 (our retrain, LB 0.317) at
# channel2.SHIPPED_PARAMS.v (LB-selected, README 2026-09-27); "public" = the public reference weights.
# V_PROBE is None for a shipped submission; set it only for a pre-registered LB v-probe (README).
RUNS = {  # name -> ([(checkpoint file, view), ...], pool fingerprint file); views' logits are averaged
    "all": ([("fpnet_all_best.pt", "single")], "fp_fpnet.npy"),  # models/fpnet/all/best.pt, flat
    "public": ([("fp_single_s2.pt", "single")], "fp_public.npy"),  # prvsiyan/casmi26-fp-models-v2 (CC0)
    "public_s2m1": ([("fp_single_s2.pt", "single"), ("fp_merged_m1.pt", "merged")], "fp_public.npy"),
    "s_ctr_aug": ([("fpnet_s_ctr_aug_best.pt", "single")], "fp_fpnet.npy"),  # R1: public recipe, our data
    "r1r2": ([("fpnet_s_ctr_aug_best.pt", "single"), ("fpnet_m_ctr_aug_best.pt", "merged")], "fp_fpnet.npy"),  # R1 + R2
    # seed bag: R1 + R2 (default seed) and R1 + R2 seed 1 (2026-09-30), 4 views averaged
    "bag4": ([("fpnet_s_ctr_aug_best.pt", "single"), ("fpnet_m_ctr_aug_best.pt", "merged"),
              ("fpnet_s_ctr_aug_seed1_best.pt", "single"), ("fpnet_m_ctr_aug_seed1_best.pt", "merged")], "fp_fpnet.npy"),
    # FPNet v2 attempt 1 (decision log 1c, 2026-10-02): R1 seed 1 + R2-v2 seed 1, the pair judged on report A
    # against R1 seed 1 + R2 seed 1; submitted only if report A mixed >= +0.02 with CI > 0
    "r1s1_r2v2": ([("fpnet_s_ctr_aug_seed1_best.pt", "single"), ("fpnet_m_ctr_aug_v2_seed1_best.pt", "merged")],
                  "fp_fpnet.npy"),
    # R1 + R2 retrained on every train molecule (kaggle/fpnet_train_{s,m}_ctr_aug_full, 2026-10-03; reach sheet,
    # lever 2): no local validation possible, judged on the LB only
    "r1r2_full": ([("fpnet_s_ctr_aug_full.pt", "single"), ("fpnet_m_ctr_aug_full.pt", "merged")], "fp_fpnet.npy"),
}
# bag4 LB probe (decision log 2026-09-30): report A mixed +0.008 [+0.001, +0.016]; adopt if LB >= 0.317, else back to r1r2
# REFERENCE = v35, LB 0.359 (2026-10-07, adopted by the pre-fixed bar >= 0.354; +0.005 is inside noise): v34 with
# ISDB_RANKER_U 0.25. v34, LB 0.354 (2026-10-06, >= 0.346: demonstrated gain): v31 + ISDB_RANKER_U 0.5.
# v31, LB 0.340: RUN "r1r2_full", RANKER = GATEFREE_BAG (Class 1 at 80 %), ISDB_U None, ISDB_RANKER_U None,
# PUBCHEM_SLOTS (5, 10, 15, 20, 25).
# Previous reference = v29, LB 0.336, the formula: RUN "r1r2_full", RANKER None, ISDB_U 8.0, same PUBCHEM_SLOTS.
# Second-engine LB probes (docs/research/2026-10-06-second-engine-inventory-sheet.md), all with RUN "r1r2" (the FPNet
# the ranker tables were built with), RANKER = GATEFREE_BAG, ISDB_U None, PUBCHEM_SLOTS None; like-for-like formula on
# the LB = 0.317: v30 (weight 80 %) 0.333, v32 (90 %) 0.332, v33 (65 %) 0.326.
RUN, V_PROBE, FP_MAX_LIB, GATE_PROBE = "r1r2_full", None, None, None
# Trained ranker for the ungated candidates (sub-project C, dataset alherma7/casmi2026-ranker); None = the formula.
# LB: with-lib 0.247, no-lib 0.297 < formula 0.317 (README, 2026-09-28). c1w = mixed Class 1 + 2 with
# test-like Class-1 weights (scripts/train_ranker_c1w.py; A1 +0.022, A2 +0.065) -> LB 0.313, not adopted.
# Evidence ranker (spec 2026-09-30): a list = seed bag, e.g. [f"ranker_evidence_s{i}.txt" for i in range(5)];
# its self-check files are "<name>_check.parquet" and it needs RDKit (wheel from casmi2026-mist).
# Gate-free bag (scripts/train_ranker_gatefree.py --with-report-a --c1-share 0.8 --final-bag): Class 1 at 80 % of the
# group weight, trained on every group incl. report A; OOF report A: A1 -0.002, A2 +0.088 (no-lib-hit groups -0.004).
# Weight probes: GATEFREE_C1 "0.9" (v32) and "0.65" (v33); local curve in the sheet.
GATEFREE_C1 = "0.8"
GATEFREE_BAG = [f"ranker_gf_ra_c1_{GATEFREE_C1}_s{i}.txt" for i in range(5)]
# ISDB step 2 probe (v36; sheet, "ISDB paso 2"): the same ranker retrained with the ISDB block (--isdb), no term on top.
# OOF report A vs the v35 arm: A2 +0.014 [-0.002, +0.029], A1 +0.004 [-0.011, +0.019]. LB 0.353 (v37, 2026-10-07) <= 0.353:
# harm by the pre-fixed bar, NOT adopted (v36 = same file, failed at start with an empty log right after the dataset re-version).
GATEFREE_ISDB_BAG = [f"ranker_gfi_ra_c1_0.8_s{i}.txt" for i in range(5)]
# Ranker without class1_tims (sheet docs/research/2026-10-13-ranker-without-tims-sheet.md, passed: training Class 2
# +0.009 [+0.003, +0.015], no Class-1 cost): train_ranker_gatefree.py --with-report-a --isdb-control --c1-share 0.615,
# class1_tims left out, --final-bag. v42, LB 0.363 (2026-10-16) >= 0.359 (pre-fixed bar): ADOPTED, new reference
# (+0.004 = half a molecule, inside noise; predicted 0.359-0.365).
NOTIMS_BAG = [f"ranker_gf_ra_notims_0.615_s{i}.txt" for i in range(5)]
# Second evidence block (sheet docs/research/2026-10-20-ranker-feature-families-sheet.md): the v42 ranker retrained with
# the 23 EV2 features (train_ranker_gatefree.py ... --ev2 --final-bag --save-as ranker_gf_ra_ev2_0.615); probe only if the
# sheet's pre-registered rule passes, bar LB >= 0.369 (non-inferiority). Needs RDKit (the evidence check below installs it).
EV2_BAG = [f"ranker_gf_ra_ev2_0.615_s{i}.txt" for i in range(5)]
# Class-1 cross-instrument bag (docs/research/2026-11-10-class1-cross-instrument-sheet.md, FAILED locally; probed on
# the old computer as kernel v49 with the v35 config, not with v43). Not used.
C1X_BAG = [f"ranker_gf_ra_c1x_0.615_s{i}.txt" for i in range(5)]
RANKER = NOTIMS_BAG  # GATEFREE_BAG = v35 reference (0.359); None = the formula; GATEFREE_ISDB_BAG = v37 probe (0.353)
RANKER_CHECKS = {"ranker_r1r2.txt": "ranker_check.parquet",  # self-check sample saved with each model
                 "ranker_r1r2_nolib.txt": "ranker_r1r2_nolib_check.parquet",
                 "ranker_r1r2_mixed.txt": "ranker_r1r2_mixed_check.parquet",
                 "ranker_r1r2_c1w.txt": "ranker_r1r2_c1w_check.parquet"}
# MIST view averaged with FPNet, spec 2026-09-28 (dataset alherma7/casmi2026-mist); False = shipped 0.317
MIST = False  # LB with MIST 0.279 < formula 0.317 (README, 2026-09-29)
# ISDB simulated library (decision log section 5 item 4; dataset alherma7/casmi2026-isdb, isdb_library.parquet):
# report A mixed +0.021 [+0.009, +0.033] and report B +0.0065 [+0.0017, +0.0122] at u = 8. None = shipped 0.317.
ISDB_U = None  # 8.0 with the formula (v29); the ranker path rejects the ISDB term
# Libraries for the term: positive LOTUS (v22) [+ negative LOTUS: LB probe, decision log 4b; report A +0.015, B +0.0015]
ISDB_FILES = ["isdb_library.parquet", "isdb_library_neg.parquet"]  # v23 LB 0.330, reference (decision log 4b)
# ISDB on top of the gate-free ranker, no retraining (second-engine sheet 2026-10-06, "ISDB con el ranker", step 1):
# order by z(ranker score) + ISDB_RANKER_U * z(ISDB similarity). 0.25 = reference v35, LB 0.359 (sheet, "Sonda del
# peso 0.25"); 0.5 = v34, LB 0.354; None = v31, LB 0.340.
ISDB_RANKER_U = 0.25  # None with GATEFREE_ISDB_BAG (v37 probe)
# ISDB step 2: True when RANKER was trained with the ISDB block (train_ranker_gatefree.py --isdb), so the library is
# loaded even with both ISDB weights at None.
RANKER_HAS_ISDB = False  # True with GATEFREE_ISDB_BAG (v37 probe)
# Weight probe (docs/research/2026-10-02-combination-experiment-sheet.md, Resultado): W_PROBE = 24.0 with ISDB_U = 16.0
# gave report A mixed +0.027 [+0.016, +0.039], report B +0.006 [+0.000, +0.012]. None = shipped w = 16.
W_PROBE = None  # w = 24 with ISDB_U = 16: LB 0.327 < 0.330 (v25, 2026-10-03), not adopted
# PubChem-only channel (docs/research/2026-10-03-reach-experiment-sheet.md; dataset alherma7/casmi2026-pubchem, built by
# scripts/build_pubchem_tier.py): PubChem structures outside the pool, ranked by FPNet, at fixed slots of molecules
# the library does not recognise. None = off (reference v23). Needs RDKit (wheel from casmi2026-mist).
PUBCHEM_CHECK_N = 12  # molecules of the commit-run self-check (see below)
PUBCHEM_SLOTS = (5, 10, 15, 20, 25)  # v29, 2026-10-03: LB 0.336 = v27 (tie), adopted by the pre-registered bar (>= 0.336); None = v27
# Diagnostic probe (docs/research/2026-10-08-pubchem-join-premise-sheet.md, "Sonda de calibración"): True = every
# list is ONLY the molecule's 25 best PubChem-only structures. Not a candidate submission: its LB score measures the
# share of the test outside the pool and inside PubChem times how well FPNet ranks it. False = reference.
PUBCHEM_ONLY = False
# LB census (docs/research/2026-11-15-lb-census-sheet.md): with PUBCHEM_ONLY, the tier the lists come from. None = the
# PubChem tier (alherma7/casmi2026-pubchem, every run up to v49); "f5" / "pcl" = the PubChemLite tiers built by
# scripts/build_pcl_tier.py (datasets casmi2026-f5-tier / casmi2026-pcl-tier), chosen by their tier_info.json name and
# checked against its row count. No popularity with these tiers (PUBCHEM_POP must be None).
PUBCHEM_TIER = None
# Popularity inside the PubChem-only channel (docs/research/2026-10-20-pubchem-channel-popularity-sheet.md; tier_pop.npy
# from kernel alherma7/casmi2026-tier-popularity, scripts/build_tier_popularity.py): order the channel by
# z(f . z) + PUBCHEM_POP * pop over the 2000 Morgan-best plus the 200 most popular of the window. None = v43.
PUBCHEM_POP = None  # 0.15 = P1 probe v44 (with PUBCHEM_ONLY)
# De-duplicate the final list by the metric identity (stereo-free tautomer-canonical InChIKey14, metric v14) and refill
# the freed slots (docs/research/2026-10-12-status-and-plan.md, phase 0.2). False = every submission up to v37.
METRIC_DEDUP = False
# Diagnostic probe (same plan, phase 1.1): keep only the first TOP_K guesses of every list. TOP_K = 1 on the reference
# measures how much of the LB score comes from rank 1. Not a candidate submission. None = reference.
TOP_K = None
# PubChem popularity on top of the gate-free ranker (docs/research/2026-10-17-popularity-sheet.md; dataset
# alherma7/casmi2026-popularity, pool_popularity.parquet from scripts/build_pubchem_popularity.py): order by
# z(ranker) + ISDB term + RANKER_POP * (log(1 + substances) + log(1 + PubMed articles)). None = v42.
RANKER_POP = 0.15  # v43, LB 0.369 (2026-10-17): adopted (>= 0.363), new reference; None = v42 (0.363)
# Test-to-test propagation (sheet docs/research/2026-10-28-test-propagation-sheet.md, step 2, LB probes): after every
# molecule is ranked, reorder each list by + u * T, T from the molecule's spectral neighbours among the test molecules
# (similarity >= 0.5) and their top candidates. Form "M" (ours): best neighbour, softmax over its top 5 (tau 1); form
# "N" (NAP Consensus): sum over neighbours of sig(sim * max Tanimoto to their top 10). u = 4 for both (chosen on tuning
# folds 0-2 in step 0a). Host 2026-10-26: automated unsupervised processing across test spectra is allowed.
# None = v43.
TEST_PROPAGATION = None  # TP-M v46 and TP-N v47 both LB 0.366 < v43 0.369 (2026-10-28): not adopted; None = v43. e.g. {"form": "M", "u": 4.0, "tau": 1.0, "top_k": 5} / {"form": "N", "u": 4.0, "top_k": 10}
# FRIGID stage (see the top): after the v43 submission.csv is written, generate for the molecules the ranker is least
# sure about until FRIGID_DEADLINE and put each first proposal at rank FRIGID_RANK. Any failure leaves the v43 file
# untouched. The commit run (dummy test) does FRIGID_COMMIT_N molecules only; the hidden rerun does FRIGID_RERUN_N,
# None = the clock. F (v5, clock, 8h20) ended in a Kaggle 'system error'; F3 (v6, 3) scored 0.369 = v43 (2026-10-23):
# the rerun path works, so F is retried on the clock with a 7h30 deadline (~1 h of margin to the 9 h limit).
FRIGID_RANK, FRIGID_COMMIT_N, FRIGID_RERUN_N = 3, 3, None
# True = the GPU-image baseline: same kernel, same image, v43 on the CPU, no generation (isolates the image's effect on
# the lists: on the dummy test 37 of 400 rows differ from the CPU kernel below rank 1, rank 1 identical)
FRIGID_SKIP = False
FRIGID_DEADLINE = T_START + 7 * 3600 + 30 * 60
VIEWS, FP_NAME = RUNS[RUN]
params = channel2.SHIPPED_PARAMS if V_PROBE is None else dataclasses.replace(channel2.SHIPPED_PARAMS, v=V_PROBE)
if FP_MAX_LIB is not None:
    params = dataclasses.replace(params, fp_max_lib=FP_MAX_LIB)
if GATE_PROBE is not None:
    params = dataclasses.replace(params, gate_tau=GATE_PROBE)
if ISDB_U is not None:
    params = dataclasses.replace(params, u=ISDB_U)
if W_PROBE is not None:
    params = dataclasses.replace(params, w=W_PROBE)
if ISDB_RANKER_U is not None:
    params = dataclasses.replace(params, ranker_u=ISDB_RANKER_U)
if RANKER_POP is not None:
    params = dataclasses.replace(params, ranker_pop=RANKER_POP)
print(f"FPNet run {RUN}: {VIEWS} + {FP_NAME}, {params}", flush=True)

def ensure_rdkit():
    import importlib.util
    import subprocess

    if importlib.util.find_spec("rdkit") is None:  # the Kaggle image has no RDKit; the wheel ships in casmi2026-mist
        # the grader's pinned version (src/config.py RDKIT_VERSION_REQUIRED) for this Python: cp312 in casmi2026-mist
        # (CPU image), cp313 in casmi2026-frigid-env (GPU image); never FRIGID's own RDKit wheel
        wheel = find_one(f"rdkit-2026.3.3-cp{sys.version_info[0]}{sys.version_info[1]}-*.whl")
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", str(wheel)], check=True)


ranker_path = None
if RANKER is not None:
    import lightgbm
    import numpy as np
    import pandas as pd

    from src import ranker

    names = RANKER if isinstance(RANKER, list) else [RANKER]
    paths = [find_one(name) for name in names]
    for name, path in zip(names, paths):
        check = pd.read_parquet(find_one(RANKER_CHECKS.get(name, name.replace(".txt", "_check.parquet"))))
        got = ranker.predict(ranker.load(path), check)
        assert np.allclose(got, check["expected"].to_numpy(), atol=1e-6), f"ranker self-check failed: {name}"
    ranker_path = paths if isinstance(RANKER, list) else paths[0]
    if any(ranker.uses_evidence(model) or ranker.uses_ev2(model) for model in map(ranker.load, paths)):
        ensure_rdkit()  # fragmentation features parse candidate SMILES
    print(f"lightgbm {lightgbm.__version__}; ranker self-check ok for {len(paths)} model(s)", flush=True)

mist_ckpt = mist_dir = None
if MIST:
    ensure_rdkit()
    from src import mist_view

    mist_ckpt = find_one("mist_msg.pt")
    worst = mist_view.self_check_max_diff(mist_view.load_encoder(mist_ckpt), find_one("mist_check.npz"))
    if not worst < 1e-5:
        raise RuntimeError(f"MIST self-check failed: max diff {worst}")
    mist_dir = find_one(mist_view.MORGAN_FILE).parent
    print(f"MIST self-check ok (max diff {worst:.1e}); assets in {mist_dir}", flush=True)

if METRIC_DEDUP:
    ensure_rdkit()
    from src import evaluate  # noqa: F401  fail now, not after the whole run, if the RDKit version is not the grader's

pubchem_dir = pubchem_params = None
if PUBCHEM_SLOTS is not None:
    ensure_rdkit()
    from src import pubchem_channel

    import json

    import numpy as np

    # Tiers by folder, never by the first pc_mass.npy in alphabetical order: with a PubChemLite tier attached that
    # would silently pick the wrong one (census sheet, review blocker 1).
    tier_dirs = [Path(p).parent for p in sorted(glob.glob("/kaggle/input/**/pc_mass.npy", recursive=True))]
    tier_names = {d: json.loads((d / "tier_info.json").read_text())["name"] if (d / "tier_info.json").exists()
                  else None for d in tier_dirs}
    chosen = [d for d in tier_dirs if tier_names[d] == PUBCHEM_TIER]
    assert chosen, f"PUBCHEM_TIER = {PUBCHEM_TIER!r}: tiers found {tier_names}"
    if len(chosen) > 1:  # one dataset mounted under two paths: take the first, as find_one does
        print(f"PubChem tier {PUBCHEM_TIER!r} found {len(chosen)} times, using {chosen[0]}", flush=True)
    pubchem_dir = chosen[0]
    tier_rows = len(np.load(pubchem_dir / "pc_mass.npy", mmap_mode="r"))
    if PUBCHEM_TIER is not None:
        assert PUBCHEM_ONLY and PUBCHEM_POP is None, "the PubChemLite tiers are census-only and have no popularity"
        expected_rows = json.loads((pubchem_dir / "tier_info.json").read_text())["rows"]
        assert tier_rows == expected_rows, f"tier {PUBCHEM_TIER}: {tier_rows:,} rows, expected {expected_rows:,}"
    print(f"PubChem tier {PUBCHEM_TIER or 'pubchem'}: {pubchem_dir}, {tier_rows:,} rows", flush=True)
    pubchem_params = pubchem_channel.PubChemParams(slots_gentle=tuple(PUBCHEM_SLOTS))
    if PUBCHEM_ONLY:
        pubchem_params = dataclasses.replace(pubchem_params, only=True, n_keep=25)
    pubchem_pop_path = None
    if PUBCHEM_POP is not None:
        pubchem_params = dataclasses.replace(pubchem_params, pop_weight=PUBCHEM_POP)
        pubchem_pop_path = find_one("tier_pop.npy")
    print(f"PubChem channel: {pubchem_dir}, {pubchem_params}", flush=True)
    # Self-check: the visible test is drawn from train, so every molecule has a library hit and the channel never
    # runs on a commit. Rank PUBCHEM_CHECK_N windows with random logits here (result discarded) so the RDKit wheel,
    # the memory-mapped tier and the worker pool are exercised before the hidden rerun.
    import numpy as np
    import pandas as pd

    from src import fpnet

    check_bits = fpnet.load_checkpoint(find_one(VIEWS[0][0]), "cpu")[1]
    check_test = pd.read_parquet(find_one("test.parquet"), columns=["molecule_id", "precursor_mz", "adduct"])
    check_masses = [(m, x) for m, x in submission.molecule_masses(check_test).items() if not np.isnan(x)][:PUBCHEM_CHECK_N]
    rng = np.random.default_rng(0)
    check_start = time.time()
    check_lists = pubchem_channel.pubchem_lists(
        [(m, x, rng.normal(size=len(check_bits)).astype(np.float32), frozenset()) for m, x in check_masses],
        pubchem_dir, check_bits, pubchem_params, 4, lambda message: print(message, flush=True),
        **({"pop_path": pubchem_pop_path} if PUBCHEM_POP is not None else {}))
    listed = [len(v) for v in check_lists.values()]
    print(f"PubChem self-check: {len(listed)} molecules, {sum(n > 0 for n in listed)} with a list, "
          f"{(time.time() - check_start) / max(len(listed), 1):.1f} s per molecule", flush=True)
    assert listed and max(listed) > 0, "PubChem self-check produced no candidates"

start = time.time()
frame = submission.build_channel2_submission(
    find_one("train.parquet"),
    find_one("test.parquet"),
    find_one("pool.parquet").parent,
    log=lambda message: print(f"[{time.time() - start:7.1f}s] {message}", flush=True),
    params=params,
    fpnet_fp_name=FP_NAME,
    fpnet_views=[(find_one(name), view) for name, view in VIEWS],
    ranker_path=ranker_path,
    mist_checkpoint=mist_ckpt,
    mist_dir=mist_dir,
    simlib_path=([find_one(name) for name in ISDB_FILES]
                 if ISDB_U is not None or ISDB_RANKER_U is not None or RANKER_HAS_ISDB else None),
    pubchem_dir=pubchem_dir,
    pubchem_params=pubchem_params,
    **({"metric_dedup": True} if METRIC_DEDUP else {}),  # the argument exists only in src versions after 2026-10-12
    **({"popularity_path": find_one("pool_popularity.parquet")} if RANKER_POP is not None else {}),
    **({"pubchem_pop_path": pubchem_pop_path} if PUBCHEM_POP is not None else {}),
    **({"diagnostics": (frigid_diag := {})} if FRIGID else {}),
    **({"propagation": __import__("src.propagation", fromlist=["x"]).PropagationParams(**TEST_PROPAGATION)}
       if TEST_PROPAGATION is not None else {}),  # imported only when on: an older src dataset still runs v43
)
if TOP_K is not None:
    frame["smiles"] = frame["smiles"].str.split(";").str[:TOP_K].str.join(";")
    print(f"TOP_K = {TOP_K}: every list cut to its first {TOP_K} guess(es)", flush=True)
if PUBCHEM_ONLY:  # census: molecules whose list is not the empty-list fallback (a lower bound on what can score)
    listed = int((frame["smiles"] != submission.FALLBACK_SMILES).sum())
    print(f"PUBCHEM_ONLY ({PUBCHEM_TIER or 'pubchem'}): {listed:,} of {len(frame):,} molecules with a tier list", flush=True)
frame.to_csv("/kaggle/working/submission.csv", index=False)

guesses = frame["smiles"].str.count(";") + 1
print(f"wrote {len(frame):,} rows; guesses per molecule min={guesses.min()} max={guesses.max()}")
print(frame.head())


def frigid_stage():
    """Feasibility sheet, step 2. Inputs are written with the pipeline's own environment; then FRIGID's offline
    environment is installed into the system (it downgrades numpy: nothing of the pipeline runs after this point) and
    both the generation and the merge run in fresh subprocesses."""
    import pandas as pd

    from src import frigid_stage as fs
    from src import mist_model

    import gc

    import torch

    rerun = bool(os.environ.get("KAGGLE_IS_COMPETITION_RERUN"))
    env_dir = find_one("frigid_env_marker.txt").parent
    marker = dict(line.split(" ", 1) for line in (env_dir / "frigid_env_marker.txt").read_text().splitlines())
    here = {"python": sys.version.split()[0], "torch": torch.__version__}
    if any(marker[k] != v for k, v in here.items()):  # the wheels were built for another image
        raise RuntimeError(f"FRIGID environment built for {marker}, image has {here}")
    test_df = pd.read_parquet(find_one("test.parquet"))
    selected = fs.select(test_df, frigid_diag, frame,
                         valid_formula=lambda f: fs.frigid_formula_ok(f) and mist_model.has_valid_els(f))
    inputs = Path("/kaggle/tmp/frigid_inputs")
    order = fs.write_inputs(selected, inputs)
    print(f"[frigid] rerun {rerun}; {len(frigid_diag)} molecules scored, {len(selected)} selectable, {len(order)} "
          f"written; first top_raw {order['top_raw'].head(3).round(3).tolist()}", flush=True)
    del test_df
    gc.collect()
    if order.empty:
        print("[frigid] nothing to generate", flush=True)
        return
    repo = Path("/kaggle/tmp/FRIGID")
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xzf", str(env_dir / "FRIGID.tar.gz"), "-C", str(repo)], check=True)
    t = time.time()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--find-links",
                    str(env_dir / "wheels"), "-r", str(env_dir / "frigid_requirements.txt")], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "jax", "jaxlib", "tensorflow", "tf-keras",
                    "flax"], check=False)
    patch = ("import importlib.util; from pathlib import Path; p = Path(importlib.util.find_spec('safe').origin); "
             "t = p.read_text(); line = 'from .converter import SAFEConverter, decode, encode'; "
             "t.splitlines()[-1:] == [line] or p.write_text(''.join(f'# {x}\\n' for x in t.splitlines()) + line + '\\n')")
    subprocess.run([sys.executable, "-c", patch], check=True)  # env/fix_safe_imports.sh, as in kaggle/frigid_np/
    hf = Path("/kaggle/tmp/hf")
    if not hf.exists():
        shutil.copytree(env_dir / "hf", hf)
    print(f"[frigid] offline install {time.time() - t:.0f}s", flush=True)
    env = {**{k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}, "USE_TF": "0", "USE_JAX": "0", "USE_FLAX": "0", "USE_TORCH": "1",
           "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1", "HF_HOME": str(hf), "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
    proposals = Path("/kaggle/working/frigid_proposals.csv")
    driver = [sys.executable, str(package_dir / "frigid_driver.py"), "--repo", str(repo), "--inputs", str(inputs),
              "--mist", str(find_one("casmi2026-frigid-setup/mist_msg.pt")),  # the copy the measured runs used
              "--dlm", str(find_one("casmi2026-frigid-setup/DLM.ckpt")),
              "--token-model", str(find_one("token_model.joblib")), "--deadline", str(FRIGID_DEADLINE),
              "--out", str(proposals)] + ([] if rerun and FRIGID_RERUN_N is None
                                        else ["--limit", str(FRIGID_RERUN_N if rerun else FRIGID_COMMIT_N)])
    try:  # a hang must not run into Kaggle's limit: the timeout ends it, the proposals written so far still count
        limit = None if "--limit" not in driver else int(driver[-1])  # a capped run must not hang for hours either
        timeout = FRIGID_DEADLINE - time.time() + 900 if limit is None else min(FRIGID_DEADLINE - time.time() + 900,
                                                                                limit * 1200 + 600)
        subprocess.run(driver, env=env, check=False, timeout=max(timeout, 60))
    except subprocess.TimeoutExpired:
        print("[frigid] driver timed out", flush=True)
    shutil.copy("/kaggle/working/submission.csv", "/kaggle/working/submission_v43.csv")  # rehearsal: diff vs CPU kernel
    subprocess.run([sys.executable, "-m", "src.frigid_stage", "merge", "--submission", "/kaggle/working/submission.csv",
                    "--proposals", str(proposals), "--order", str(inputs / "order.csv"), "--rank", str(FRIGID_RANK)],
                   env=env, cwd=str(package_root), check=True)


if FRIGID and FRIGID_SKIP:
    print("[frigid] FRIGID_SKIP: GPU-image baseline, v43 lists only", flush=True)
elif FRIGID:
    try:
        frigid_stage()
    except Exception as exc:  # noqa: BLE001  the v43 submission.csv stays as written above
        print(f"[frigid] stage failed, v43 submission kept: {exc!r}", flush=True)
    print(f"[frigid] total {time.time() - T_START:.0f}s", flush=True)
