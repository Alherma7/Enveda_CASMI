"""Kaggle submission notebook: Channel 1 + Channel 2 + FPNet (sub-project B) + trained ranker (sub-project C).

Runs offline. The project's `src/` package comes from the private
`alherma7/casmi2026-src` dataset (FPNet weights: private `alherma7/casmi2026-fpnet`) (see kaggle/README.md); all the logic lives in
`src/submission.py`, which is unit-tested in the repo.
"""
import dataclasses
import glob
import shutil
import sys
import time
from pathlib import Path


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
}
RUN, V_PROBE, FP_MAX_LIB = "r1r2", None, None
# Trained ranker for the ungated candidates (sub-project C, dataset alherma7/casmi2026-ranker); None = the formula.
RANKER = None  # LB: with-lib 0.247, no-lib 0.297 < formula 0.317 (README, 2026-09-28)
RANKER_CHECKS = {"ranker_r1r2.txt": "ranker_check.parquet",  # self-check sample saved with each model
                 "ranker_r1r2_nolib.txt": "ranker_r1r2_nolib_check.parquet",
                 "ranker_r1r2_mixed.txt": "ranker_r1r2_mixed_check.parquet"}
VIEWS, FP_NAME = RUNS[RUN]
params = channel2.SHIPPED_PARAMS if V_PROBE is None else dataclasses.replace(channel2.SHIPPED_PARAMS, v=V_PROBE)
if FP_MAX_LIB is not None:
    params = dataclasses.replace(params, fp_max_lib=FP_MAX_LIB)
print(f"FPNet run {RUN}: {VIEWS} + {FP_NAME}, {params}", flush=True)

ranker_path = None
if RANKER is not None:
    import lightgbm
    import numpy as np
    import pandas as pd

    from src import ranker

    ranker_path = find_one(RANKER)
    check = pd.read_parquet(find_one(RANKER_CHECKS[RANKER]))
    got = ranker.predict(ranker.load(ranker_path), check)
    assert np.allclose(got, check["expected"].to_numpy(), atol=1e-6), "ranker self-check failed"
    print(f"lightgbm {lightgbm.__version__}; ranker self-check ok on {len(check)} rows", flush=True)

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
)
frame.to_csv("/kaggle/working/submission.csv", index=False)

guesses = frame["smiles"].str.count(";") + 1
print(f"wrote {len(frame):,} rows; guesses per molecule min={guesses.min()} max={guesses.max()}")
print(frame.head())
