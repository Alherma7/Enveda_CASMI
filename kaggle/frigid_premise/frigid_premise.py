"""FRIGID premise (docs/research/2026-10-16-frigid-premise-sheet.md). GPU kernel with internet: installs FRIGID
(github.com/coleygroup/FRIGID, Apache 2.0), downloads the official checkpoints (Zenodo 19685145, CC BY-NC 4.0, allowed
by the host), runs FRIGID-base (MIST encoder + diffusion decoder, true formula, no ICEBERG refinement) on the 100
enveda-180 spectra of the private dataset alherma7/casmi2026-frigid-premise, and scores exact matches by the metric
identity (stereo-free, tautomer-canonical InChIKey14) at top-1/10/25.

Without a GPU it only runs a 2-spectrum CPU check of the whole path. With a GPU: a 3-spectrum smoke run, then all
100 (the measurement) only if the smoke run produced predictions. Checkpoints come from the CPU kernel
alherma7/casmi2026-frigid-setup (kernel_sources), so no GPU time is spent downloading."""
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
FORMULA_MATCHES, MAX_ATTEMPTS = 30, 300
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
    run(["git", "clone", "--depth", "1", "https://github.com/coleygroup/FRIGID", str(REPO)])
run("git -C /kaggle/tmp/FRIGID log -1 --format=%H")
run([sys.executable, "-m", "pip", "install", "-q", "rdkit", "safe-mol==0.1.13", "datamol", "transformers==4.52.4",
     "datasets==2.18.0", "lightning==2.5.1", "hydra-core==1.3.2", "omegaconf==2.3.0", "bionemo-moco==0.0.2.1",
     "ngboost", "easydict", "jaxtyping", "einops==0.7.0", "h5py", "pyyaml"])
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

# 2. checkpoints: output of the CPU kernel alherma7/casmi2026-frigid-setup (downloaded once from Zenodo 19685145)
mist = [Path(p) for p in glob.glob("/kaggle/input/**/mist_msg.pt", recursive=True)]
dlm = [Path(p) for p in glob.glob("/kaggle/input/**/DLM.ckpt", recursive=True)]
log(f"mist: {mist}; decoder: {dlm}; GPU: {GPU}")
assert len(mist) == 1 and len(dlm) == 1, "checkpoints not mounted"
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
            "--output-dir", str(out_dir)]
    if n_spectra is not None:
        args += ["--max-spectra", str(n_spectra)]
    t_gen = time.time()
    run(args, cwd=REPO)
    log(f"{tag} generation: {time.time() - t_gen:.0f}s for {n_spectra or 100} spectra")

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
        rows.append({"spec": r["name"], "n_unique": len(keys), "rank": rank,
                     "rr25": 1 / rank if rank and rank <= 25 else 0.0})
    res = pd.DataFrame(rows)
    res.to_csv(WORK / f"frigid_scores_{tag}.csv", index=False)
    n = len(res)
    for k in (1, 10, 25):
        hits = int((res["rank"].notna() & (res["rank"] <= k)).sum())
        log(f"{tag} exact top-{k}: {hits}/{n} = {hits / n:.1%}")
    log(f"{tag} RR@25 mean {res['rr25'].mean():.4f}; unique candidates per spectrum median {res['n_unique'].median():.0f}")
    return res


if not GPU:  # CPU check of the whole path, then stop
    smoke = stage(2, "cpu_smoke")
    log(f"CPU SMOKE OK: {len(smoke)} spectra scored")
    raise SystemExit(0)
smoke = stage(3, "smoke")
assert len(smoke) == 3 and smoke["n_unique"].gt(0).all(), "smoke run produced no usable predictions"
# the 100 in blocks of 20 (only the block marked "test"), so a slow or timed-out run keeps the finished blocks
names = pd.read_csv(DATA / "split.tsv", sep="\t")["name"].tolist()
BLOCK, BUDGET = 20, 10.5 * 3600
parts = []
for b in range(0, len(names), BLOCK):
    if parts and time.time() - T0 > BUDGET - 1.3 * (time.time() - t_block):
        log(f"time budget: stopping after {sum(map(len, parts))} spectra")
        break
    t_block = time.time()
    split_b = DATA / f"split_block{b // BLOCK}.tsv"
    pd.DataFrame({"name": names, "split": ["test" if b <= i < b + BLOCK else "train" for i in range(len(names))]}
                 ).to_csv(split_b, sep="\t", index=False)
    parts.append(stage(None, f"block{b // BLOCK}", split_b))
    full = pd.concat(parts, ignore_index=True)
    full.to_csv(WORK / "frigid_scores_full.csv", index=False)
    log(f"cumulative after {len(full)}: top-25 {int((full['rank'].notna() & (full['rank'] <= 25)).sum())}/{len(full)}")
hits25 = int((full["rank"].notna() & (full["rank"] <= 25)).sum())
log(f"RULE (sheet): pass if >= 5 of 100 in top-25 -> {'PASS' if hits25 >= 5 else 'FAIL'} ({hits25} of {len(full)})")
