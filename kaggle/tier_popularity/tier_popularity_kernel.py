"""PubChem popularity per row of the PubChem tier (docs/research/2026-10-20-pubchem-channel-popularity-sheet.md).

CPU kernel with internet: streams the official PubChem FTP files and runs scripts/build_tier_popularity.py, which the
`alherma7/casmi2026-src` dataset ships next to `src/*.py`. Output in /kaggle/working: tier_pop.npy (read by the
submission kernel through kernel_sources), tier_sid.npy, tier_pmid.npy, tier_popularity.json.
"""
import glob
import runpy
import shutil
import sys
from pathlib import Path


def find_one(pattern: str) -> Path:
    matches = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not matches:
        raise FileNotFoundError(pattern)
    return Path(matches[0])


package_root = Path("/tmp/casmi_pkg")
package_dir = package_root / "src"
package_dir.mkdir(parents=True, exist_ok=True)
for source_file in find_one("submission.py").parent.glob("*.py"):
    shutil.copy(source_file, package_dir / source_file.name)
(package_dir / "__init__.py").touch()
sys.path.insert(0, str(package_root))

tier = find_one("pc_mass.npy").parent
sys.argv = ["build_tier_popularity.py", "--tier", str(tier), "--out", "/kaggle/working", "--work", "/tmp/tier_pop_work"]
runpy.run_path(str(package_dir / "build_tier_popularity.py"), run_name="__main__")
