"""FRIGID token-length model (sheet docs/research/2026-10-21-frigid-np-sheet.md, step A). CPU kernel with internet:
FRIGID's package does not ship the formula -> SAFE-token-count model its sampler uses (without it the 2026-10-17 run
drew lengths uniformly in 20-99, so only ~7 % of generations matched the formula and a spectrum took ~300 s). This
kernel trains it the way FRIGID's token_models/ does (token_utils.process_smiles_to_features: SAFE encoding with
FRIGID's tokenizer, element counts as features; NGBoost with a Normal distribution), on the structures of
MassSpecGym's `train` fold, validated on `val`, with one fixed configuration instead of 1,024 Optuna trials. Output:
token_model.joblib + token_model_features.json (load_token_model reads both), mounted by the GPU kernel."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.update({"USE_TF": "0", "USE_JAX": "0", "USE_FLAX": "0", "USE_TORCH": "1",
                   "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
                   # FRIGID's utils_data setdefault()s these to "1" (offline); here the tokenizer must be downloaded
                   "HF_HUB_OFFLINE": "0", "HF_DATASETS_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"})
T0 = time.time()
WORK, REPO = Path("/kaggle/working"), Path("/kaggle/tmp/FRIGID")
MSG_URL = "https://huggingface.co/datasets/roman-bushuiev/MassSpecGym/resolve/main/data/MassSpecGym.tsv"
FEATURES = ["As", "B", "Br", "C", "Cl", "F", "H", "I", "N", "O", "P", "S", "Se", "Si"]  # train_opt_msg.py


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def run(cmd):
    log("$ " + (cmd if isinstance(cmd, str) else " ".join(map(str, cmd))))
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True)
    print((r.stdout + r.stderr)[-4000:], flush=True)
    if r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode})")


Path("/kaggle/tmp").mkdir(exist_ok=True)
run(["git", "clone", "--depth", "1", "https://github.com/coleygroup/FRIGID", str(REPO)])
run("git -C /kaggle/tmp/FRIGID log -1 --format=%H")
# exactly the GPU kernel's install line (bionemo-moco pins numpy < 2 and scikit-learn >= 1.6), so the joblib pickle
# loads there; optuna only for importing token_utils
run([sys.executable, "-m", "pip", "install", "-q", "--retries", "10", "--timeout", "120", "rdkit", "safe-mol==0.1.13", "datamol", "transformers==4.52.4",
     "datasets==2.18.0", "lightning==2.5.1", "hydra-core==1.3.2", "omegaconf==2.3.0", "bionemo-moco==0.0.2.1",
     "ngboost", "easydict", "jaxtyping", "einops==0.7.0", "h5py", "pyyaml"])
run([sys.executable, "-m", "pip", "install", "-q", "--retries", "10", "--timeout", "120", "optuna"])
run([sys.executable, "-c", "import numpy, sklearn, ngboost; print('VERSIONS numpy', numpy.__version__, 'sklearn', "
     "sklearn.__version__, 'ngboost', ngboost.__version__)"])
run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "jax", "jaxlib", "tensorflow", "tf-keras", "flax"])
import importlib.util  # noqa: E402
safe_init = Path(importlib.util.find_spec("safe").origin)  # env/fix_safe_imports.sh
text = safe_init.read_text()
if "from .converter import SAFEConverter, decode, encode" not in text.splitlines()[-1:]:
    safe_init.write_text("".join(f"# {line}\n" for line in text.splitlines())
                         + "from .converter import SAFEConverter, decode, encode\n")
run(["wget", "-q", "-O", "/kaggle/tmp/MassSpecGym.tsv", MSG_URL])

# token_utils resolves its tokenizer cache relative to token_models/ ('../data/safes/')
sys.path[:0] = [str(REPO / "src"), str(REPO / "token_models")]
os.chdir(REPO / "token_models")
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import token_utils  # noqa: E402
from ngboost import NGBRegressor  # noqa: E402
from ngboost.distns import Normal  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402

msg = pd.read_csv("/kaggle/tmp/MassSpecGym.tsv", sep="\t", usecols=["smiles", "inchikey", "fold"])
msg = msg.drop_duplicates("inchikey")
frames = {}
for fold in ("train", "val"):
    smiles = msg.loc[msg["fold"] == fold, "smiles"]
    frames[fold] = token_utils.process_smiles_to_features(smiles, FEATURES, n_workers=os.cpu_count())
    log(f"{fold}: {len(smiles):,} structures -> {len(frames[fold]):,} with a token count; "
        f"tokens median {frames[fold]['n_tokens'].median():.0f}")
x_tr, y_tr = frames["train"][FEATURES].to_numpy(float), frames["train"]["n_tokens"].to_numpy(float)
x_va, y_va = frames["val"][FEATURES].to_numpy(float), frames["val"]["n_tokens"].to_numpy(float)
model = NGBRegressor(Dist=Normal, Base=DecisionTreeRegressor(criterion="friedman_mse", max_depth=6, min_samples_leaf=10,
                                                             random_state=42),
                     n_estimators=1500, learning_rate=0.02, minibatch_frac=0.5, random_state=42, verbose=False)
model.fit(x_tr, y_tr, X_val=x_va, Y_val=y_va, early_stopping_rounds=100)
dist = model.pred_dist(x_va)
mean, sigma = dist.loc, dist.scale
log(f"val: MAE {np.abs(mean - y_va).mean():.2f} tokens; within +-3 sigma*lambda=3 window "
    f"{(np.abs(mean - y_va) <= 3 * np.sqrt(sigma * 3)).mean():.1%}; NLL {-dist.logpdf(y_va).mean():.3f}; "
    f"best iteration {model.best_val_loss_itr}")
# the uniform 20-99 fallback of the 2026-10-17 run, for comparison
log(f"val tokens in [20, 99]: {((y_va >= 20) & (y_va <= 99)).mean():.1%}; spread of the truth: "
    f"p5 {np.percentile(y_va, 5):.0f}, p95 {np.percentile(y_va, 95):.0f}")
import sklearn  # noqa: E402
import ngboost  # noqa: E402
joblib.dump(model, WORK / "token_model.joblib")
(WORK / "token_model_versions.json").write_text(json.dumps(
    {"numpy": np.__version__, "sklearn": sklearn.__version__, "ngboost": ngboost.__version__}))
(WORK / "token_model_features.json").write_text(json.dumps(FEATURES))
log("saved token_model.joblib + token_model_features.json")
