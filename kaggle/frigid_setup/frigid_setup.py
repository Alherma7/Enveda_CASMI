"""FRIGID setup on CPU (no GPU quota): (1) download the official checkpoints once (Zenodo 19685145) and keep DLM.ckpt +
mist_msg.pt as this kernel's output, mounted by the GPU kernel via kernel_sources; (2) find a transformers version whose
BertForMaskedLM imports on the Kaggle image and with which FRIGID's modules and the decoder checkpoint load."""
import os
import subprocess
import sys
import time
from pathlib import Path

# transformers must not import the image's TensorFlow/JAX (they need numpy 2; FRIGID's deps install numpy 1.26);
# torch >= 2.6 defaults torch.load to weights_only=True, FRIGID's loaders predate that
os.environ.update({"USE_TF": "0", "USE_JAX": "0", "USE_FLAX": "0", "USE_TORCH": "1",
                   "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"})

T0 = time.time()
WORK = Path("/kaggle/working")


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def run(cmd, check=True):
    log("$ " + (cmd if isinstance(cmd, str) else " ".join(map(str, cmd))))
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True)
    print((r.stdout + r.stderr)[-5000:], flush=True)
    if check and r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode})")
    return r.returncode == 0


PY = sys.executable
run(f"{PY} -c \"import sys, torch, numpy; print(sys.version); print(torch.__version__, numpy.__version__)\"")
run(["git", "clone", "--depth", "1", "https://github.com/coleygroup/FRIGID", "/kaggle/tmp/FRIGID"])
BASE = ["rdkit", "safe-mol==0.1.13", "datamol", "datasets==2.18.0", "lightning==2.5.1", "hydra-core==1.3.2",
        "omegaconf==2.3.0", "bionemo-moco==0.0.2.1", "ngboost", "easydict", "jaxtyping", "einops==0.7.0", "h5py", "pyyaml"]
run([PY, "-m", "pip", "install", "-q", *BASE], check=False)
IMPORT = ("import traceback\ntry:\n    from transformers.models.bert.modeling_bert import BertForMaskedLM\n"
          "    from transformers import BertForMaskedLM as B2\n    print('IMPORT OK')\nexcept Exception:\n"
          "    traceback.print_exc()\n")
Path("/kaggle/tmp/imp.py").write_text(IMPORT)
chosen = None
for version in ("4.52.4", "4.56.2"):
    run([PY, "-m", "pip", "install", "-q", f"transformers=={version}"], check=False)
    run(f"{PY} -c \"import transformers, tokenizers, huggingface_hub, safetensors; print(transformers.__version__, "
        f"tokenizers.__version__, huggingface_hub.__version__, safetensors.__version__)\"", check=False)
    run(f"{PY} /kaggle/tmp/imp.py", check=False)
    ok = subprocess.run([PY, "/kaggle/tmp/imp.py"], capture_output=True, text=True).stdout.strip().endswith("IMPORT OK")
    log(f"transformers {version}: {'OK' if ok else 'FAILS'}")
    if ok:
        chosen = version
        break
log(f"CHOSEN transformers = {chosen}")

# safe's __init__ fix (FRIGID env/fix_safe_imports.sh)
import importlib.util  # noqa: E402
safe_init = Path(importlib.util.find_spec("safe").origin)
text = safe_init.read_text()
if "from .converter import SAFEConverter, decode, encode" not in text.splitlines()[-1:]:
    safe_init.write_text("".join(f"# {line}\n" for line in text.splitlines())
                         + "from .converter import SAFEConverter, decode, encode\n")

# checkpoints -> output
run(["wget", "-q", "-O", "/kaggle/tmp/ckpt.tar.gz",
     "https://zenodo.org/records/19685145/files/frigid_pretrained_checkpoints.tar.gz?download=1"])
run(["tar", "-xzf", "/kaggle/tmp/ckpt.tar.gz", "-C", str(WORK), "DLM.ckpt", "mist_msg.pt"])
run(f"ls -la {WORK}")

# FRIGID modules + decoder load on CPU
LOAD = """
import sys, torch, traceback
sys.path.insert(0, '/kaggle/tmp/FRIGID/src')
try:
    from dlm.sampler import Sampler
    from mist.models import SpectraEncoderGrowing
    from mist.data import get_paired_spectra
    print('FRIGID IMPORTS OK')
    ck = torch.load('/kaggle/working/DLM.ckpt', map_location='cpu', weights_only=False)
    print('ckpt keys', list(ck.keys())[:10])
    sd = ck.get('state_dict', ck)
    n = sum(v.numel() for v in sd.values() if hasattr(v, 'numel'))
    print('params in state_dict', n)
except Exception:
    traceback.print_exc()
"""
Path("/kaggle/tmp/load.py").write_text(LOAD)
run(f"{PY} /kaggle/tmp/load.py", check=False)

# CPU smoke of the whole benchmark path on 2 spectra (the GPU kernel then only generates)
import glob  # noqa: E402
import shutil  # noqa: E402
import yaml  # noqa: E402
src = Path(glob.glob("/kaggle/input/**/labels.tsv", recursive=True)[0]).parent
data = Path("/kaggle/tmp/data")
shutil.copytree(src, data)
cfg = yaml.safe_load(Path("/kaggle/tmp/FRIGID/configs/spec2mol_benchmark_msg.yaml").read_text())
cfg["data"] = {"datadir": str(data), "labels_file": str(data / "labels.tsv"), "split_file": str(data / "split.tsv"),
               "spec_folder": str(data / "spec_files"),
               "subform_folder": str(data / "subformulae" / "default_subformulae"), "hf_cache_dir": None}
cfg["mist_encoder"]["checkpoint"], cfg["dlm"]["checkpoint"] = str(WORK / "mist_msg.pt"), str(WORK / "DLM.ckpt")
cfg["output"]["results_dir"] = "/kaggle/tmp/smoke_out"
Path("/kaggle/tmp/smoke.yaml").write_text(yaml.safe_dump(cfg))
t = time.time()
try:
    r = subprocess.run([PY, "scripts/benchmark_spec2mol.py", "--config", "/kaggle/tmp/smoke.yaml",
                        "--mist-checkpoint", str(WORK / "mist_msg.pt"), "--dlm-checkpoint", str(WORK / "DLM.ckpt"),
                        "--split", "test", "--max-spectra", "2", "--formula-matches", "30", "--max-attempts", "300",
                        "--output-dir", "/kaggle/tmp/smoke_out"], cwd="/kaggle/tmp/FRIGID", capture_output=True,
                       text=True, timeout=3600)
    print((r.stdout + r.stderr)[-6000:], flush=True)
    log(f"CPU smoke exit {r.returncode} in {time.time() - t:.0f}s")
    pred = Path("/kaggle/tmp/smoke_out/predictions.csv")
    if pred.exists():
        import pandas as pd  # noqa: E402
        p = pd.read_csv(pred)
        print(p.iloc[:, :6].to_string(), flush=True)
        log(f"SMOKE OK: {len(p)} rows, {sum(c.startswith('pred_smiles_') for c in p.columns)} prediction columns")
except subprocess.TimeoutExpired:
    log("CPU smoke timed out after 1 h")
log("done")
