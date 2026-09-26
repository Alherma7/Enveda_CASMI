"""Kaggle submission notebook: Channel 1 + Channel 2 + FPNet (sub-project B).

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

# Which FPNet weights to submit. The shipped configuration is the public reference weights at
# channel2.SHIPPED_PARAMS.v (LB-selected, plan 2026-09-26 Task 0.3); "all" = our own weights.
# V_PROBE is None for a shipped submission; set it only for a pre-registered LB v-probe (README).
RUNS = {
    "all": ("fpnet_all_best.pt", "fp_fpnet.npy"),  # models/fpnet/all/best.pt, flat (the CLI skips folders)
    "public": ("fp_single_s2.pt", "fp_public.npy"),  # prvsiyan/casmi26-fp-models-v2 (CC0)
}
RUN, V_PROBE = "public", 2.0
CHECKPOINT, FP_NAME = RUNS[RUN]
params = channel2.SHIPPED_PARAMS if V_PROBE is None else dataclasses.replace(channel2.SHIPPED_PARAMS, v=V_PROBE)
V = params.v
print(f"FPNet run {RUN}: {CHECKPOINT} + {FP_NAME}, v={V}", flush=True)

start = time.time()
frame = submission.build_channel2_submission(
    find_one("train.parquet"),
    find_one("test.parquet"),
    find_one("pool.parquet").parent,
    log=lambda message: print(f"[{time.time() - start:7.1f}s] {message}", flush=True),
    params=params,
    fpnet_checkpoint=find_one(CHECKPOINT),
    fpnet_fp_name=FP_NAME,
)
frame.to_csv("/kaggle/working/submission.csv", index=False)

guesses = frame["smiles"].str.count(";") + 1
print(f"wrote {len(frame):,} rows; guesses per molecule min={guesses.min()} max={guesses.max()}")
print(frame.head())
