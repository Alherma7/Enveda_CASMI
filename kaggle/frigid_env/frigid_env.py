"""Offline environment for FRIGID inside the submission (docs/research/2026-10-22-frigid-submission-feasibility-sheet.md,
step 2). GPU image on purpose: it is the image the submission runs on (Python 3.13; the CPU image is 3.12), so the
wheels match. With internet: installs FRIGID's dependencies exactly as kaggle/frigid_np/frigid_np.py (the run that
measured 5/20 and 3/4), records which packages that added or changed (pip freeze before/after), downloads those exact
versions as wheels (--no-deps), packs FRIGID's code at the pinned commit and caches the SAFE tokenizer FRIGID loads from
Hugging Face. Output (/kaggle/working/frigid_env/) is mounted by the submission kernel through kernel_sources."""
import os
import subprocess
import sys
import time
from pathlib import Path

COMMIT = "d242a2c06d671e0fb6fbc1a5b31f0e19e24b456d"
# = kaggle/frigid_np/frigid_np.py, with the versions its measured runs resolved pinned (rdkit 2026.09.1, ngboost 0.3.12)
PACKAGES = ["rdkit==2026.9.1", "safe-mol==0.1.13", "datamol", "transformers==4.52.4", "datasets==2.18.0",
            "lightning==2.5.1", "hydra-core==1.3.2", "omegaconf==2.3.0", "bionemo-moco==0.0.2.1", "ngboost==0.3.12",
            "easydict", "jaxtyping", "einops==0.7.0", "h5py", "pyyaml"]
MEASURED = {"numpy": "1.26.4", "scikit-learn": "1.6.1", "ngboost": "0.3.12", "transformers": "4.52.4",
            "rdkit": "2026.9.1"}  # log of casmi2026-frigid-np-run v2/v3; the token model was built with these
GRADER_RDKIT = "rdkit==2026.3.3"  # src/config.py RDKIT_VERSION_REQUIRED, for the pipeline on this Python
OUT = Path("/kaggle/working/frigid_env")
WHEELS = OUT / "wheels"
T0 = time.time()


def run(cmd, check=True, env=None):
    print(f"[{time.time() - T0:6.0f}s] $ {cmd if isinstance(cmd, str) else ' '.join(map(str, cmd))}", flush=True)
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, env=env)
    print((r.stdout + r.stderr)[-4000:], flush=True)
    if check and r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode})")
    return r


def freeze():
    out = run([sys.executable, "-m", "pip", "freeze", "--all"]).stdout
    return {line.split("==")[0].lower().replace("_", "-"): line.strip() for line in out.splitlines() if "==" in line}


WHEELS.mkdir(parents=True, exist_ok=True)
run(f"{sys.executable} --version; nvidia-smi --query-gpu=name --format=csv")
before = freeze()
torch_version = run([sys.executable, "-c", "import torch; print(torch.__version__)"]).stdout.strip()
repo = Path("/kaggle/tmp/FRIGID")
run(["git", "clone", "https://github.com/coleygroup/FRIGID", str(repo)])
run(["git", "-C", str(repo), "checkout", "-q", COMMIT])
run(f"git -C {repo} archive --format=tar.gz -o {OUT / 'FRIGID.tar.gz'} {COMMIT}")
run([sys.executable, "-m", "pip", "install", "-q", "--retries", "10", "--timeout", "120", *PACKAGES])
after = freeze()
for name, version in MEASURED.items():
    assert after.get(name, "").split("==")[-1] == version, f"{name}: {after.get(name)} != measured {version}"
assert torch_version == run([sys.executable, "-c", "import torch; print(torch.__version__)"]).stdout.strip()
changed = sorted(spec for name, spec in after.items() if before.get(name) != spec)
removed = sorted(name for name in before if name not in after)
print(f"added or changed: {len(changed)}; removed: {removed}", flush=True)
(OUT / "frigid_requirements.txt").write_text("\n".join(changed) + "\n")
missing = []
for spec in changed:
    r = run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "--only-binary", ":all:", "-d", str(WHEELS), spec],
            check=False)
    if r.returncode != 0:  # sdist only: build the wheel here, on the same image
        r = run([sys.executable, "-m", "pip", "wheel", "-q", "--no-deps", "-w", str(WHEELS), spec], check=False)
        if r.returncode != 0:
            missing.append(spec)
print(f"wheels: {len(list(WHEELS.glob('*.whl')))} for {len(changed)} requirements; missing {missing}", flush=True)
assert not missing, f"no wheel for {missing}"
assert list(WHEELS.glob("numpy-1.26.4-*.whl")), "numpy 1.26.4 wheel missing"
# every requirement resolvable from the folder alone (pip download ignores what is installed, unlike install --dry-run)
run([sys.executable, "-m", "pip", "download", "-q", "--no-index", "--no-deps", "--find-links", str(WHEELS), "-d",
     "/kaggle/tmp/offline_check", "-r", str(OUT / "frigid_requirements.txt")])
# the grader's RDKit for the v43 part of the submission on this image (casmi2026-mist only ships cp312)
run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "--only-binary", ":all:", "-d", str(OUT / "grader_rdkit"),
     GRADER_RDKIT])
assert list((OUT / "grader_rdkit").glob(f"rdkit-2026.3.3-cp{sys.version_info[0]}{sys.version_info[1]}-*.whl"))

# SAFE tokenizer: FRIGID's get_tokenizer tries the local cache first (local_files_only=True)
import importlib.util  # noqa: E402

safe_init = Path(importlib.util.find_spec("safe").origin)  # env/fix_safe_imports.sh, as in frigid_np.py
text = safe_init.read_text()
if "from .converter import SAFEConverter, decode, encode" not in text.splitlines()[-1:]:
    safe_init.write_text("".join(f"# {line}\n" for line in text.splitlines())
                         + "from .converter import SAFEConverter, decode, encode\n")
env = {**os.environ, "HF_HOME": "/kaggle/tmp/hf_dl", "HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0",
       "HF_DATASETS_OFFLINE": "0", "USE_TF": "0", "USE_JAX": "0", "USE_FLAX": "0"}
load = ("from safe.tokenizer import SAFETokenizer; tk = SAFETokenizer.from_pretrained('datamol-io/safe-gpt', "
        "local_files_only={}).get_pretrained(); print('tokenizer OK', len(tk))")
run([sys.executable, "-c", load.format(False)], env=env)
# the Hugging Face cache keeps files as symlinks into blobs/: copy real files so the kernel output carries them
import shutil  # noqa: E402

shutil.copytree("/kaggle/tmp/hf_dl", OUT / "hf", symlinks=False)
assert not [p for p in (OUT / "hf").rglob("*") if p.is_symlink()], "symlinks left in the HF cache copy"
run([sys.executable, "-c", load.format(True)], env={**env, "HF_HOME": str(OUT / "hf"), "HF_HUB_OFFLINE": "1",
                                                    "TRANSFORMERS_OFFLINE": "1"})
(OUT / "frigid_env_marker.txt").write_text(f"python {sys.version.split()[0]}\ntorch {torch_version}\nfrigid {COMMIT}\n"
                                           f"requirements {len(changed)}\nremoved {removed}\n")
run(f"du -sh {OUT} {WHEELS} {OUT / 'hf'}")
print("FRIGID ENV OK", flush=True)
