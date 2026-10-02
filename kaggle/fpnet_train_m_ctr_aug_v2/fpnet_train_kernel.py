"""Kaggle training kernel for FPNet (sub-project B), variant "m_ctr_aug_v2" (decision log 1c, 2026-10-02): R2 seed 1
with the public v2 FPNet's differences together -- 8 layers, 160 peaks, intensity [sqrt(I), I], collision-energy
embedding + known flag, number of merged spectra (`fpnet.FPNet(version=2)`). Control: R2 seed 1
(`m_ctr_aug_seed1`), same data, recipe and seed. The element auxiliary head is left out (isomers in a mass
window share their formula, and its loss weight is not in the public code). Also from the public v2 training
code: half of each batch structure-uniform, merges within (structure, polarity), merged inputs carry the mean
known energy, and 10% of known energies hidden in training.

Runs as a committed background session, so the laptop can be off. The `src/`
package comes from the private `alherma7/casmi2026-src` dataset; the frozen
cohorts, bit selection and pool fingerprints from `alherma7/casmi2026-fpnet-inputs`;
the pool from `alherma7/casmi2026-pool`. The spectra store is rebuilt here from
the competition's train.parquet. Training fits itself to the session's time
budget (`--max-hours`, see `fpnet_train.budget_total_steps`). Outputs:
/kaggle/working/m_ctr_aug_v2_seed1/{best.pt,last.pt,history.csv}.
"""
import glob
import shutil
import sys
import time
from pathlib import Path

SEED = 1  # 2026-09-30 seed bag; R1/R2 of 2026-09-26 were the default seed (config.RANDOM_STATE)
RUN = f"m_ctr_aug_v2_seed{SEED}"
MAX_PEAKS = 160
EXTRA_ARGS = ["--contrastive-k", "63", "--augment", "--val-every", "2000", "--lr-floor", "0.02", "--beta2", "0.98",
              "--val-exclude-only-lib", "enveda-180", "--merge-p", "0.6", "--layers", "8", "--version", "2",
              "--structure-half", "--ce-dropout", "0.1"]
SESSION_HOURS = 10.5  # under the 11 h of weekly GPU quota left on 2026-10-02 (sessions stop at 12 h)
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
spectra_store.build_store(find_one("train.parquet"), store_dir, max_peaks=MAX_PEAKS,
                          log=lambda m: print(f"[{time.time() - start:7.1f}s] {m}", flush=True))
inputs = find_one("cohorts.json").parent
hours_left = SESSION_HOURS - (time.time() - start) / 3600
print(f"setup done in {(time.time() - start) / 60:.1f} min; training budget {hours_left:.2f} h", flush=True)
fpnet_train.main([
    "--out", f"/kaggle/working/{RUN}", "--epochs", str(EPOCHS), "--max-hours", f"{hours_left:.2f}",
    "--cohorts", str(inputs / "cohorts.json"), "--bits", str(inputs / "bits.npy"),
    "--fp-path", str(inputs / "fp_fpnet.npy"), "--pool-dir", str(find_one("pool.parquet").parent),
    "--store-dir", str(store_dir), "--log-every", "500", "--seed", str(SEED), *EXTRA_ARGS,
])
