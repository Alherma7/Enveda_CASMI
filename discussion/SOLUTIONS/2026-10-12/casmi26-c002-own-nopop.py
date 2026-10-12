# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Nebou Rocket.
"""CASMI 2026 自作パイプラインの提出ノート本体です (Internet Off)。

流れ:
1. 付属データセット (shogomiyawaki/casmi26-own-assets) から wheel を入れ、モジュールを読み込みます。
2. train.parquet から構造表とライブラリ (参照スペクトルの索引) をその場で作ります。競技データは再配布しません。
3. 構造プール = train の構造 ∪ COCONUT。分子ごとに候補の特徴量を作り、学習済みランカーで並べます。
4. 上位 25 件を submission.csv に書きます。分子ごとに失敗しても、代わりの候補で必ず埋めます。
"""
import glob
import os
import subprocess
import sys
import time

T0 = time.time()
RANKER = "ranker_nopop.txt"  # 資産データセット内のランカー (提出ごとに差し替えます)
ASSET = os.path.dirname(sorted(glob.glob("/kaggle/input/**/kaggle_assets.txt", recursive=True))[0])
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", ASSET,
                "rdkit==2026.3.3", "ms_entropy==1.5.3"], check=True)
sys.path.insert(0, ASSET)

from multiprocessing import Pool  # noqa: E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem.Descriptors import ExactMolWt  # noqa: E402

from iso_model import Model, fp_of  # noqa: E402
from pipeline import Featurizer, Library, spectra_from_rows  # noqa: E402

RDLogger.DisableLog("rdApp.*")
COMP = sorted(glob.glob("/kaggle/input/**/enveda-CASMI26-molecule-id-mass-spectra", recursive=True)
              + glob.glob("/kaggle/input/competitions/*casmi*", recursive=False))[0]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
log = lambda *a: print(f"[{time.time() - T0:7.0f}s]", *a, flush=True)
log("assets", ASSET, "comp", COMP, "device", DEV)

# ---------- 構造プール ----------
cols = ["normalized_smiles", "inchikey14", "molecular_formula", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
tr = pq.read_table(f"{COMP}/train.parquet", columns=cols)
ik = tr["inchikey14"].to_numpy(zero_copy_only=False)
mols = (pd.DataFrame({"ik14": ik, "smiles": tr["normalized_smiles"].to_numpy(zero_copy_only=False),
                      "formula": tr["molecular_formula"].to_numpy(zero_copy_only=False)})
        .drop_duplicates("ik14").sort_values("ik14").reset_index(drop=True))


def _mass(s):
    m = Chem.MolFromSmiles(s)
    return ExactMolWt(m) if m is not None else np.nan


with Pool(os.cpu_count()) as p:
    mols["mass"] = p.map(_mass, mols.smiles, chunksize=2000)
    fp_tr = np.stack(p.map(fp_of, mols.smiles, chunksize=2000))
coco = pd.read_parquet(f"{ASSET}/coco_mols.parquet")
pool = pd.concat([mols, coco[["ik14", "smiles", "formula", "mass"]]], ignore_index=True)
fp = np.concatenate([fp_tr, np.load(f"{ASSET}/coco_fp.npy")])
del fp_tr
pop = pd.read_parquet(f"{ASSET}/pop_pool.parquet").set_index("ik14")["pop"]
pool["pop"] = pool.ik14.map(pop).fillna(0.0).to_numpy()
log("pool", len(pool))

# ---------- ライブラリ ----------
mol_idx = pd.Series(np.arange(len(mols)), index=mols.ik14).reindex(ik).to_numpy()
mz_col, it_col = tr["ms2_mzs"].combine_chunks(), tr["ms2_normalized_intensities"].combine_chunks()
off = mz_col.offsets.to_numpy()
mz_all, it_all = mz_col.values.to_numpy(), it_col.values.to_numpy()
prec = tr["precursor_mz"].to_numpy()
mzs, its = [], []
for i in range(len(prec)):
    mz, it = mz_all[off[i]:off[i + 1]], it_all[off[i]:off[i + 1]]
    k = (mz <= prec[i] + 2.5) & (it >= 1e-3)
    mz, it = mz[k], it[k]
    if len(mz) > 64:
        j = np.argpartition(-it, 64)[:64]
        mz, it = mz[j], it[j]
    o = np.argsort(mz)
    mzs.append(mz[o].astype(np.float32))
    its.append(it[o].astype(np.float32))
del tr, mz_col, it_col, mz_all, it_all
lib = Library(mzs, its, prec, mol_idx)
del mzs, its
log("library built")

# ---------- モデルとランカー ----------
models = []
for c in sorted(glob.glob(f"{ASSET}/iso_*.pt")):
    ck = torch.load(c, map_location="cpu", weights_only=True)
    m = Model(ck["args"]["d"], ck["args"]["layers"])
    m.load_state_dict(ck["model"])
    models.append(m.to(DEV).eval())
ranker = lgb.Booster(model_file=f"{ASSET}/{RANKER}")
FEATS = ranker.feature_name()
fz = Featurizer(pool, fp, lib, models, DEV)
log("models", len(models), "features", len(FEATS))

# ---------- 推論 ----------
te = pd.read_parquet(f"{COMP}/test.parquet")
sub_ids = pd.read_csv(f"{COMP}/sample_submission.csv").molecule_id.tolist()
out, n_fail = {}, 0
for mid, g in te.groupby("molecule_id"):
    try:
        d = fz.features(spectra_from_rows(g.itertuples(index=False)))
        if len(d) == 0:
            raise ValueError("no candidates")
        d["score"] = ranker.predict(d[FEATS])
        d = d.sort_values("score", ascending=False)
        smi, seen = [], set()
        for c in d.cand.to_numpy():
            k = pool.ik14.iat[c]
            if k not in seen:
                seen.add(k)
                smi.append(pool.smiles.iat[c])
            if len(smi) == 25:
                break
        out[mid] = ";".join(smi)
    except Exception as ex:  # 失敗しても提出は止めません
        n_fail += 1
        print("fail", mid, repr(ex))
sub = pd.DataFrame({"molecule_id": sub_ids})
sub["smiles"] = sub.molecule_id.map(out).fillna("C")
sub.to_csv("submission.csv", index=False)
log("done", len(sub), "fail", n_fail)
