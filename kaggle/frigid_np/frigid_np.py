"""FRIGID on natural products unseen by MIST (docs/research/2026-10-21-frigid-np-sheet.md, step B). GPU kernel with
internet: installs FRIGID (github.com/coleygroup/FRIGID, Apache 2.0), runs FRIGID-base (MIST encoder + diffusion
decoder, true formula, no ICEBERG refinement) with the token-length model of alherma7/casmi2026-frigid-np-setup on the
30 spectra of the private dataset alherma7/casmi2026-frigid-np (20 report A natural products unseen by MIST = the
decision group, 10 seen = pipeline control), and scores exact matches by the metric identity (stereo-free,
tautomer-canonical InChIKey14) at top-1/10/25. Adapted from kaggle/frigid_premise/frigid_premise.py.

Without a GPU it only runs a 2-spectrum CPU check. With a GPU: a 3-spectrum smoke run, then the 10 controls (the
pipeline gate: >= 2 in the top-25, else stop), then the 20. Checkpoints come from alherma7/casmi2026-frigid-setup."""
import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# transformers must not import the image's TensorFlow/JAX (they need numpy 2; FRIGID's deps install numpy 1.26);
# torch >= 2.6 defaults torch.load to weights_only=True, FRIGID's loaders predate that
os.environ.update({"USE_TF": "0", "USE_JAX": "0", "USE_FLAX": "0", "USE_TORCH": "1",
                   "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"})
# STEP1 (docs/research/2026-10-22-frigid-submission-feasibility-sheet.md, paso 1): the faster configuration on the same 30
# spectra; False = the 2026-10-21 run (v2: 30 / 300, 5 of 20 unseen and 7 of 10 controls in the top-25)
STEP1 = True
FORMULA_MATCHES, MAX_ATTEMPTS = (10, 150) if STEP1 else (30, 300)
BUDGET = 3 * 3600  # sheet: hard stop at 3 h
V2_HITS = {"unseen": {"np_004", "np_011", "np_014", "np_016", "np_018"},  # frigid_scores_*.csv of v2
           "control": {"np_020", "np_022", "np_024", "np_025", "np_027", "np_028", "np_029"}}
V2_TOP1 = {"unseen": {"np_004", "np_011", "np_016", "np_018"},  # the submission inserts only pred_smiles_1
           "control": {"np_020", "np_024", "np_025", "np_027", "np_028", "np_029"}}
V2_SECONDS = {"unseen": 334.0, "control": 155.0}  # per spectrum, v2 log
# no --n-gpus: at d242a2c the multi-GPU worker unpacks 7 of the 8 values generate_with_formula_filter returns, every
# worker dies and the main process waits forever on its result queue
WORK = Path("/kaggle/working")
REPO, DATA = Path("/kaggle/tmp/FRIGID"), Path("/kaggle/tmp/data")
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def run(cmd, **kw):
    log("$ " + (cmd if isinstance(cmd, str) else " ".join(map(str, cmd))))
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, **kw)
    tail = (r.stdout + r.stderr)[-6000:]
    print(tail, flush=True)
    if r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode})")
    return r


# 1. code + dependencies (no ms-pred: FRIGID-base needs no ICEBERG)
Path("/kaggle/tmp").mkdir(exist_ok=True)
if not REPO.exists():
    run(["git", "clone", "https://github.com/coleygroup/FRIGID", str(REPO)])
# pinned: upstream 5d879f9 (2026-10-21) switched to a new MIST checkpoint format that rejects our Zenodo 19685145
# checkpoints; d242a2c is the commit the premise run and the token-model kernel used
run(["git", "-C", str(REPO), "checkout", "-q", "d242a2c06d671e0fb6fbc1a5b31f0e19e24b456d"])
run("git -C /kaggle/tmp/FRIGID log -1 --format=%H")
run([sys.executable, "-m", "pip", "install", "-q", "--retries", "10", "--timeout", "120", "rdkit", "safe-mol==0.1.13", "datamol", "transformers==4.52.4",
     "datasets==2.18.0", "lightning==2.5.1", "hydra-core==1.3.2", "omegaconf==2.3.0", "bionemo-moco==0.0.2.1",
     "ngboost", "easydict", "jaxtyping", "einops==0.7.0", "h5py", "pyyaml"])
run([sys.executable, "-c", "import numpy, sklearn, ngboost; print('VERSIONS numpy', numpy.__version__, 'sklearn', "
     "sklearn.__version__, 'ngboost', ngboost.__version__)"])
# the image's JAX/TensorFlow break on numpy 1.26 and POT/transformers import them if present; FRIGID uses neither
run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "jax", "jaxlib", "tensorflow", "tf-keras", "flax"])
# env/fix_safe_imports.sh: the safe package's __init__ imports its trainer, which breaks with newer transformers
import importlib.util  # noqa: E402
safe_init = Path(importlib.util.find_spec("safe").origin)
text = safe_init.read_text()
if "from .converter import SAFEConverter, decode, encode" not in text.splitlines()[-1:]:
    safe_init.write_text("".join(f"# {line}\n" for line in text.splitlines())
                         + "from .converter import SAFEConverter, decode, encode\n")
run([sys.executable, "-c", "import sys; sys.path.insert(0, '/kaggle/tmp/FRIGID/src'); import torch, transformers, "
     "rdkit; from dlm.sampler import Sampler; from mist.models import SpectraEncoderGrowing; print('FRIGID imports OK', "
     "torch.__version__, torch.cuda.is_available(), transformers.__version__, rdkit.__version__)"])
GPU = __import__("torch").cuda.is_available()
N_GPUS = __import__("torch").cuda.device_count() if GPU else 0
if GPU:
    run("nvidia-smi --query-gpu=name,memory.total --format=csv")
log(f"GPUs: {N_GPUS}")

# 2. checkpoints: output of the CPU kernel alherma7/casmi2026-frigid-setup (downloaded once from Zenodo 19685145)
mist = [Path(p) for p in glob.glob("/kaggle/input/**/mist_msg.pt", recursive=True)]
dlm = [Path(p) for p in glob.glob("/kaggle/input/**/DLM.ckpt", recursive=True)]
log(f"mist: {mist}; decoder: {dlm}; GPU: {GPU}")
token = [Path(p) for p in glob.glob("/kaggle/input/**/token_model.joblib", recursive=True)]
log(f"token model: {token}")
assert len(mist) == 1 and len(dlm) == 1 and len(token) == 1, "checkpoints / token model not mounted"
assert token[0].with_name("token_model_features.json").exists(), "token model features missing"
# fail now (minutes into the session), not inside the first generation: the pickle must load with these versions
import json  # noqa: E402
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import ngboost  # noqa: E402
import sklearn  # noqa: E402
built = json.loads(token[0].with_name("token_model_versions.json").read_text())
here = {"numpy": np.__version__, "sklearn": sklearn.__version__, "ngboost": ngboost.__version__}
log(f"token model built with {built}; here {here}")
_tm = joblib.load(token[0])
_feat = json.loads(token[0].with_name("token_model_features.json").read_text())
_d = _tm.pred_dist([[{"C": 20, "H": 24, "O": 6}.get(e, 0) for e in _feat]])  # C20H24O6
log(f"token model check: C20H24O6 -> mean {float(_d.loc[0]):.1f} tokens, scale {float(_d.scale[0]):.2f}")
dlm_ckpt = dlm[0]

# 3. data: the private dataset, copied to a writable place
src = Path(glob.glob("/kaggle/input/**/labels.tsv", recursive=True)[0]).parent
if DATA.exists():
    shutil.rmtree(DATA)
shutil.copytree(src, DATA)
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem.MolStandardize import rdMolStandardize  # noqa: E402

RDLogger.DisableLog("rdApp.*")
TAUT = rdMolStandardize.TautomerEnumerator()


def key14(smiles):
    mol = Chem.MolFromSmiles(str(smiles)) if isinstance(smiles, str) and smiles else None
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    try:
        mol = TAUT.Canonicalize(mol)
    except Exception:  # noqa: BLE001
        pass
    return Chem.MolToInchiKey(mol)[:14]


def stage(n_spectra, tag, split_file=DATA / "split.tsv"):
    out_dir = WORK / f"frigid_out_{tag}"
    cfg = yaml.safe_load((REPO / "configs/spec2mol_benchmark_msg.yaml").read_text())
    cfg["data"] = {"datadir": str(DATA), "labels_file": str(DATA / "labels.tsv"), "split_file": str(split_file),
                   "spec_folder": str(DATA / "spec_files"),
                   "subform_folder": str(DATA / "subformulae" / "default_subformulae"), "hf_cache_dir": None}
    cfg["mist_encoder"]["checkpoint"], cfg["dlm"]["checkpoint"] = str(mist[0]), str(dlm_ckpt)
    cfg["evaluation"]["max_spectra"] = n_spectra
    cfg["output"]["results_dir"] = str(out_dir)
    (WORK / f"config_{tag}.yaml").write_text(yaml.safe_dump(cfg))

    # 4. generation
    args = [sys.executable, "scripts/benchmark_spec2mol.py", "--config", str(WORK / f"config_{tag}.yaml"),
            "--mist-checkpoint", str(mist[0]), "--dlm-checkpoint", str(dlm_ckpt), "--split", "test",
            "--formula-matches", str(FORMULA_MATCHES), "--max-attempts", str(MAX_ATTEMPTS),
            "--output-dir", str(out_dir), "--token-model", str(token[0])]
    if n_spectra is not None:
        args += ["--max-spectra", str(n_spectra)]
    t_gen = time.time()
    run(args, cwd=REPO)
    log(f"{tag} generation: {time.time() - t_gen:.0f}s for {n_spectra or 'all test-split'} spectra")

    # 5. scoring by the metric identity
    pred = pd.read_csv(out_dir / "predictions.csv")
    cohort = pd.read_csv(DATA / "cohort.csv").set_index("spec")
    cols = sorted([c for c in pred.columns if c.startswith("pred_smiles_")], key=lambda c: int(c.rsplit("_", 1)[1]))
    rows = []
    for _, r in pred.iterrows():
        truth = key14(cohort.loc[r["name"], "smiles"])
        keys, seen = [], set()
        for c in cols:
            k = key14(r[c])
            if k and k not in seen:
                seen.add(k)
                keys.append(k)
        rank = keys.index(truth) + 1 if truth in keys else None
        rows.append({"spec": r["name"], "group": cohort.loc[r["name"], "group"], "n_unique": len(keys), "rank": rank,
                     "rr25": 1 / rank if rank and rank <= 25 else 0.0})
    res = pd.DataFrame(rows)
    res.to_csv(WORK / f"frigid_scores_{tag}.csv", index=False)
    n = len(res)
    for k in (1, 10, 25):
        hits = int((res["rank"].notna() & (res["rank"] <= k)).sum())
        log(f"{tag} exact top-{k}: {hits}/{n} = {hits / n:.1%}")
    log(f"{tag} RR@25 mean {res['rr25'].mean():.4f}; unique candidates per spectrum median {res['n_unique'].median():.0f}")
    return res


def hits(res, k=25):
    return int((res["rank"].notna() & (res["rank"] <= k)).sum())


def group_stage(group, tag):
    cohort = pd.read_csv(DATA / "cohort.csv")
    split = DATA / f"split_{tag}.tsv"
    pd.DataFrame({"name": cohort["spec"], "split": np.where(cohort["group"] == group, "test", "train")}
                 ).to_csv(split, sep="\t", index=False)
    t = time.time()
    res = stage(None, tag, split)
    secs = (time.time() - t) / max(len(res), 1)
    log(f"{tag}: {time.time() - t:.0f}s for {len(res)} spectra ({secs:.0f} s each)")
    res.attrs["seconds"] = secs
    return res


if not GPU:  # CPU check of the whole path on 2 controls (never a decision spectrum), then stop
    cohort_all = pd.read_csv(DATA / "cohort.csv")
    smoke_split = DATA / "split_smoke.tsv"
    pd.DataFrame({"name": cohort_all["spec"], "split": np.where(cohort_all["group"] == "control", "test", "train")}
                 ).to_csv(smoke_split, sep="\t", index=False)
    smoke = stage(2, "cpu_smoke", smoke_split)
    log(f"CPU SMOKE OK: {len(smoke)} spectra scored")
    raise SystemExit(0)
control = group_stage("control", "control")  # also the smoke run: the controls go first
assert control["n_unique"].gt(0).any(), "control run produced no usable predictions"
log(f"PIPELINE GATE (sheet): >= 2 of {len(control)} controls in the top-25 -> {hits(control)}")
if hits(control) < 2:
    log("PIPELINE GATE FAILED: stop and investigate; the 20 are not generated")
    raise SystemExit(0)
if time.time() - T0 > BUDGET:
    log("time budget spent before the decision group")
    raise SystemExit(0)
unseen = group_stage("unseen", "unseen")
pd.concat([control, unseen], ignore_index=True).to_csv(WORK / "frigid_scores_full.csv", index=False)
log(f"RULE (sheet): pass if >= 3 of 20 unseen in the top-25 -> {'PASS' if hits(unseen) >= 3 else 'FAIL'} "
    f"({hits(unseen)} of {len(unseen)}; top-1 {hits(unseen, 1)}, top-10 {hits(unseen, 10)})")
if STEP1:  # paso 1 rule (amended): keep >= 3 of the 4 unseen top-1 AND >= 5 of the 6 control top-1 AND >= 40 % faster
    pairs = (("unseen", unseen), ("control", control))
    kept25 = {g: set(r.loc[r["rank"].notna() & (r["rank"] <= 25), "spec"]) & V2_HITS[g] for g, r in pairs}
    kept1 = {g: set(r.loc[r["rank"] == 1, "spec"]) & V2_TOP1[g] for g, r in pairs}
    new1 = {g: sorted(set(r.loc[r["rank"] == 1, "spec"]) - V2_TOP1[g]) for g, r in pairs}
    speed = {g: 1 - r.attrs["seconds"] / V2_SECONDS[g] for g, r in pairs}
    ok = len(kept1["unseen"]) >= 3 and len(kept1["control"]) >= 5 and speed["unseen"] >= 0.40
    log(f"STEP1 top-1 kept unseen {sorted(kept1['unseen'])} ({len(kept1['unseen'])}/4), control "
        f"{len(kept1['control'])}/6; new top-1 {new1}; top-25 kept unseen {len(kept25['unseen'])}/5, control "
        f"{len(kept25['control'])}/7; seconds per spectrum unseen {unseen.attrs['seconds']:.0f} (faster by "
        f"{speed['unseen']:.0%}), control {control.attrs['seconds']:.0f} ({speed['control']:.0%}) -> "
        f"{'ADOPT fast config' if ok else 'KEEP 30/300'}")
