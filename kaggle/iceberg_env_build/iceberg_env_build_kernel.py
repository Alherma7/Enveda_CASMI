"""Build the ICEBERG (ms-pred) environment once, with internet, and pack it for kernels that run offline.

ICEBERG sheet docs/research/2026-10-08-iceberg-with-ranker-sheet.md, step 1, installation check. The submission
kernel has no internet and Kaggle's Python (3.13) has no torchdata wheel, so the environment cannot be installed
there. This kernel builds it under /tmp/iceberg_env (ms-pred clone + its uv environment + uv's own Python 3.11) and
writes it as /kaggle/working/iceberg_env.tar; an offline kernel attaches this kernel's output and unpacks the tar at
the SAME path, so no path inside the environment has to be rewritten (kaggle/iceberg_offline_test).
"""
import json
import os
import subprocess
import time
from pathlib import Path

MS_PRED_COMMIT = "708148c2a8eb0c32120644436fefd2fe90cd2214"  # main on 2026-10-08, the commit of kernel version 1 (None = main at run time)
ROOT = Path("/tmp/iceberg_env")  # must be the path the offline kernel unpacks to
REPO = ROOT / "ms-pred"
WORK = Path("/kaggle/working")
ENV = dict(os.environ, UV_PYTHON_INSTALL_DIR=str(ROOT / "python"), UV_CACHE_DIR="/tmp/uv_cache", UV_LINK_MODE="copy")


def sh(cmd, **kwargs):
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=True, env=ENV, **kwargs)


t0 = time.time()
ROOT.mkdir(parents=True, exist_ok=True)
sh("pip install -q uv")
sh(f"git clone -q https://github.com/coleygroup/ms-pred.git {REPO}")
if MS_PRED_COMMIT:
    sh(f"git checkout -q {MS_PRED_COMMIT}", cwd=REPO)
commit = sh("git rev-parse HEAD", cwd=REPO, capture_output=True, text=True).stdout.strip()
print("ms-pred commit", commit, flush=True)
sh("uv sync --python 3.11 --extra cu124", cwd=REPO)
sh("uv pip install pyarrow", cwd=REPO)
python = REPO / ".venv/bin/python"
sh(f"ls -l {REPO / '.venv/bin'} | head -20; cat {REPO / '.venv/pyvenv.cfg'}")
versions = sh(f"{python} -c \"import torch, dgl, rdkit, ms_pred, sys; print(sys.version.split()[0], torch.__version__, dgl.__version__, rdkit.__version__, ms_pred.__file__)\"",
              capture_output=True, text=True).stdout.strip()
print("versions:", versions, flush=True)
sh(f"rm -rf {REPO / '.git'}; du -sh {ROOT}/*")
sh(f"tar -cf {WORK / 'iceberg_env.tar'} -C {ROOT.parent} {ROOT.name}")
(WORK / "env.json").write_text(json.dumps({"ms_pred_commit": commit, "versions": versions, "root": str(ROOT),
                                           "tar_bytes": (WORK / "iceberg_env.tar").stat().st_size,
                                           "build_minutes": (time.time() - t0) / 60}, indent=1))
print((WORK / "env.json").read_text(), flush=True)
