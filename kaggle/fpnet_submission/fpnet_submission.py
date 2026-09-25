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

# Which FPNet run and weight v to submit (notebook 04, section 6: all -> v=1, no_enveda180 -> v=0.5).
# SHIPPED_PARAMS keeps v=0: FPNet failed the report gate (section 7); these are LB-only probes.
MODEL, V = "all", 1.0
params = dataclasses.replace(channel2.SHIPPED_PARAMS, v=V)
print(f"FPNet model {MODEL}, v={V}", flush=True)

start = time.time()
frame = submission.build_channel2_submission(
    find_one("train.parquet"),
    find_one("test.parquet"),
    find_one("pool.parquet").parent,
    log=lambda message: print(f"[{time.time() - start:7.1f}s] {message}", flush=True),
    params=params,
    fpnet_checkpoint=find_one(f"{MODEL}/best.pt"),
)
frame.to_csv("/kaggle/working/submission.csv", index=False)

guesses = frame["smiles"].str.count(";") + 1
print(f"wrote {len(frame):,} rows; guesses per molecule min={guesses.min()} max={guesses.max()}")
print(frame.head())
