"""Kaggle training kernel for FPNet (sub-project B), variant "m_ctr_aug_full": R2 (R1 + merge augmentation, merged
view) with the shipped recipe, trained on every train molecule (`--full-train`: tuning, report A, report B and
internal validation included), as the public `fpnet_full1`. For the final model only: its weights
cannot be evaluated locally.

Nothing is held out, so no checkpoint is selected. The run stops at step 24,000 (`--stop-step`), the step of the
shipped R2's `best.pt` (models/fpnet/m_ctr_aug/best.pt, default seed: hard-negative top-1 0.668 at step 24,000 of
27,078; the last step had 0.665), on the shipped schedule (`--max-steps 27078` = the shipped run's 3 epochs of
2,310,532 spectra, so the learning rate at every step is the shipped one; without it the 9% more spectra would
stretch the cosine). No `--max-hours`: the shipped runs took ~3.0-3.1 h to this step, far from the 12 h limit, and
a time budget could shorten the schedule. The validation metrics in the log are in-sample (`insample_*`).

Runs as a committed background session, so the laptop can be off. The `src/` package comes from the private
`alherma7/casmi2026-src` dataset (re-version it first: it needs `--full-train`); the frozen cohorts, bit selection
and pool fingerprints from `alherma7/casmi2026-fpnet-inputs` (unchanged, so the weights pair with the same
`fp_fpnet.npy`); the pool from `alherma7/casmi2026-pool`. The spectra store is rebuilt here from the competition's
train.parquet. Outputs: /kaggle/working/m_ctr_aug_full/{last.pt,history.csv} (no best.pt).
"""
import glob
import shutil
import sys
import time
from pathlib import Path

SEED = 42  # config.RANDOM_STATE, the seed of the shipped R2 (2026-09-26)
RUN = "m_ctr_aug_full"
SCHEDULE_STEPS = 27_078  # the shipped run: 3 epochs x ceil(2,310,532 / 256)
STOP_STEP = 24_000  # step of the shipped best.pt (models/fpnet/m_ctr_aug/history.csv)
EXTRA_ARGS = ["--contrastive-k", "63", "--augment", "--val-every", "2000", "--lr-floor", "0.02", "--beta2", "0.98",
              "--val-exclude-only-lib", "enveda-180", "--merge-p", "0.6"]
EPOCHS = 3
start = time.time()


def find_one(pattern: str) -> Path:
    matches = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not matches:
        raise FileNotFoundError(pattern)
    return Path(matches[0])


package_root = Path("/tmp/casmi_pkg")
package_dir = package_root / "src"
package_dir.mkdir(parents=True, exist_ok=True)
for source_file in find_one("fpnet_train.py").parent.glob("*.py"):
    shutil.copy(source_file, package_dir / source_file.name)
(package_dir / "__init__.py").touch()
sys.path.insert(0, str(package_root))

from src import fpnet_train, spectra_store  # noqa: E402

store_dir = Path("/tmp/store")
spectra_store.build_store(find_one("train.parquet"), store_dir,
                          log=lambda m: print(f"[{time.time() - start:7.1f}s] {m}", flush=True))
inputs = find_one("cohorts.json").parent
print(f"setup done in {(time.time() - start) / 60:.1f} min", flush=True)
fpnet_train.main([
    "--out", f"/kaggle/working/{RUN}", "--epochs", str(EPOCHS), "--full-train", "--max-steps", str(SCHEDULE_STEPS),
    "--stop-step", str(STOP_STEP),
    "--cohorts", str(inputs / "cohorts.json"), "--bits", str(inputs / "bits.npy"),
    "--fp-path", str(inputs / "fp_fpnet.npy"), "--pool-dir", str(find_one("pool.parquet").parent),
    "--store-dir", str(store_dir), "--log-every", "500", "--seed", str(SEED), *EXTRA_ARGS,
])
