"""FRIGID new-encoder sheet, step 1 (docs/research/2026-10-24-frigid-new-encoder-sheet.md, v3): MIST
fingerprint Tanimoto of the old encoder and the four coleygroup/MIST encoders on molecules held out from
FRIGID's generator and unseen by the noaug encoders (H), plus secondary sets and controls. CPU only.

Stages (each writes to --out and is skipped when its output exists, unless --force):
  keys     metric keys (stereo-free, tautomer-canonical InChIKey14) of MassSpecGym and NPLIB1 structures
  cohort   H_A / H_L / A16 / R0 / L56 / C_msg / C_np, one spectrum per molecule (most formula-annotated peaks)
  check    equivalence: old encoder reproduces 0.702 on the 2026-10-22 cohort; our featurisation vs MIST's
           compact caches on 100 MSG-test and 100 NPLIB1-test spectra (msg_noaug / canopus_noaug)
  measure  per encoder x molecule Tanimoto at 0.187 (generator threshold) and 0.5, blind floor
  report   per-set summary and the pre-registered RULE line

    python scripts/frigid_new_encoder_step1.py all
"""
import argparse
import glob
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import data, evaluate, mist_view  # noqa: E402

EXT = ROOT / "data/external"
MIST_NEW = EXT / "mist_new"
TRAIN = ROOT / "data/raw/train.parquet"
MSG_TSV = EXT / "msg_dl/MassSpecGym.tsv"
EXCLUDE = EXT / "frigid_dl/exclude_inchikeys.csv"
NPL_LABELS = MIST_NEW / "data/canopus_all/labels.tsv"
NPL_SPECS = MIST_NEW / "data/canopus_all/spec_files.hdf5"
COMPACT = MIST_NEW / "data/compact"
POOL = ROOT / "data/processed/pool/pool.parquet"
OLD_COHORT = ROOT / "kaggle/frigid_np_dataset/data/cohort.csv"

# name -> (checkpoint, max_peaks, loader); max_peaks None = FRIGID d242a2c featurisation, 10 = 5adba44
ENCODERS = {
    "old": (EXT / "mist_dl/mist_msg.pt", None, mist_view.load_encoder),
    "msg_noaug": (MIST_NEW / "mist_msg_noaug.ckpt", 10, mist_view.load_scaled_encoder),
    "canopus_noaug": (MIST_NEW / "mist_canopus_noaug.ckpt", 10, mist_view.load_scaled_encoder),
    "msg_aug": (MIST_NEW / "mist_msg_aug.ckpt", 10, mist_view.load_scaled_encoder),
    "canopus_aug": (MIST_NEW / "mist_canopus_aug.ckpt", 10, mist_view.load_scaled_encoder),
}
DECIDING = ("msg_noaug", "canopus_noaug")
OWN_CONTROLS = {"old": "C_msg", "msg_noaug": "C_msg", "msg_aug": "C_msg",
                "canopus_noaug": "C_np", "canopus_aug": "C_np"}
GEN_THRESHOLD, HALF = 0.187, 0.5
N_HL, N_L56, N_CNP, SEED = 51, 56, 10, 0
TOF = re.compile("tof", re.IGNORECASE)
META_COLS = ["ingest_lib", "inchikey14", "normalized_smiles", "adduct", "num_peaks", "precursor_mz",
             "instrument_type"]
SPEC_COLS = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct"]
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)


def canon_many(smiles: list[str]) -> list:
    with Pool(8) as pool:
        return pool.map(evaluate.canonicalize_to_inchikey14, smiles, chunksize=200)


def morgan(smiles: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    return _MORGAN.GetFingerprintAsNumPy(mol).astype(bool)


def tanimoto(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def neutral_formula(smiles: str) -> str:
    return CalcMolFormula(Chem.MolFromSmiles(smiles))


# ---------------------------------------------------------------- keys
def stage_keys(out: Path) -> None:
    msg = pd.read_csv(MSG_TSV, sep="\t", usecols=["smiles", "inchikey", "fold"])
    msg["raw"] = msg["inchikey"].str[:14]
    msg = msg.drop_duplicates(["smiles", "fold"])
    uniq = msg["smiles"].unique().tolist()
    canon = dict(zip(uniq, canon_many(uniq)))
    msg["canon"] = msg["smiles"].map(canon)
    msg[["raw", "canon", "fold", "smiles"]].to_parquet(out / "msg_keys.parquet")

    labels = pd.read_csv(NPL_LABELS, sep="\t", usecols=["spec", "smiles", "inchikey"])
    rows = []
    for split in ("train", "val", "test"):
        for p in sorted(glob.glob(str(COMPACT / f"canopus/{split}/part_*/names.npy"))):
            names = np.load(p)
            rows += [(n.split("_collision")[0], split) for n in names]
    npl = pd.DataFrame(rows, columns=["spec", "split"]).merge(labels, on="spec", how="left")
    if npl["smiles"].isna().any():
        raise ValueError(f"{npl['smiles'].isna().sum()} NPLIB1 compact names not in labels.tsv")
    npl["raw"] = npl["inchikey"].str[:14]
    uniq = npl["smiles"].unique().tolist()
    canon = dict(zip(uniq, canon_many(uniq)))
    npl["canon"] = npl["smiles"].map(canon)
    npl[["raw", "canon", "split", "smiles"]].drop_duplicates().to_parquet(out / "npl_keys.parquet")
    print(f"[keys] MSG {msg['raw'].nunique():,} structures, NPLIB1 {npl['raw'].nunique():,}")


def key_sets(out: Path) -> dict[str, set]:
    msg = pd.read_parquet(out / "msg_keys.parquet")
    npl = pd.read_parquet(out / "npl_keys.parquet")
    both = lambda df: set(df["raw"]) | set(df["canon"].dropna())  # noqa: E731
    ex = pd.read_csv(EXCLUDE)
    return {
        "msg_train": both(msg[msg.fold == "train"]), "msg_val": both(msg[msg.fold == "val"]),
        "msg_test": both(msg[msg.fold == "test"]), "msg_any": both(msg),
        "npl_train": both(npl[npl.split == "train"]), "npl_val": both(npl[npl.split == "val"]),
        "npl_any": both(npl), "excluded": set(ex[ex.columns[0]].astype(str).str[:14]),
    }


# ---------------------------------------------------------------- cohort
def annotated_peaks(row) -> int:
    tree = mist_view.annotate(row.ms2_mzs, row.ms2_normalized_intensities, float(row.precursor_mz),
                              row.adduct, row.formula)
    return 0 if tree is None else len(tree["output_tbl"]["formula"])


def best_spectrum(meta: pd.DataFrame, rows_by_key: dict) -> pd.DataFrame:
    """One spectrum per molecule: most formula-annotated peaks, ties -> lowest row."""
    wanted = sorted({r for rows in rows_by_key.values() for r in rows})
    spectra = data.load_rows_by_position(TRAIN, wanted, columns=SPEC_COLS)  # indexed by row position
    out = []
    for key, rows in rows_by_key.items():
        best, best_n = None, -1
        for r in sorted(rows):
            s = spectra.loc[r]
            s = s.copy()
            s["formula"] = meta.loc[r, "formula"]
            n = annotated_peaks(s)
            if n > best_n:
                best, best_n = r, n
        out.append({"key": key, "row": best, "n_annot": best_n})
    return pd.DataFrame(out)


def nearest(train_smiles: list[str], query_smiles: list[str]) -> np.ndarray:
    fps = [_MORGAN.GetFingerprint(Chem.MolFromSmiles(s)) for s in train_smiles if Chem.MolFromSmiles(s)]
    return np.array([max(DataStructs.BulkTanimotoSimilarity(_MORGAN.GetFingerprint(Chem.MolFromSmiles(q)), fps))
                     for q in query_smiles])


def stage_cohort(out: Path) -> None:
    ks = key_sets(out)
    meta = data.load_metadata(TRAIN, columns=META_COLS)
    pool = pd.read_parquet(POOL, columns=["inchikey14", "source"])
    coconut = set(pool.loc[pool.source == "coconut", "inchikey14"])

    ra = meta[meta.ingest_lib == "enveda-np-examples"]
    lib = meta[~meta.ingest_lib.isin(["enveda-180", "enveda-np-examples"]) & (meta.adduct == "[M+H]+")
               & (meta.num_peaks >= 10) & meta.precursor_mz.between(150, 1200)
               & meta.inchikey14.isin(coconut) & meta.instrument_type.astype(str).str.contains(TOF)]
    lib = lib[~lib.inchikey14.isin(set(ra.inchikey14))]
    sub = pd.concat([ra, lib])
    smiles = sub.drop_duplicates("inchikey14").set_index("inchikey14")["normalized_smiles"]
    canon = dict(zip(smiles.index, canon_many(smiles.tolist())))
    meta.loc[sub.index, "canon"] = sub["inchikey14"].map(canon)
    meta.loc[sub.index, "formula"] = sub["normalized_smiles"].map(
        {s: neutral_formula(s) for s in sub["normalized_smiles"].unique()})
    ra, lib = meta.loc[ra.index], meta.loc[lib.index]

    def inset(df, name):  # raw or canonical key in a structure set (conservative for "seen")
        return df.inchikey14.isin(ks[name]) | df.canon.isin(ks[name])

    mist_ok = ra.adduct.isin(set(mist_view.MIST_ION))
    ra_mh = ra[ra.adduct == "[M+H]+"]
    held = lambda df: df.inchikey14.isin(ks["excluded"])  # noqa: E731
    sets = {}
    hA = ra_mh[held(ra_mh) & (inset(ra_mh, "msg_val") | inset(ra_mh, "msg_test")) & ~inset(ra_mh, "msg_train")
               & ~inset(ra_mh, "npl_train")]
    sets["H_A"] = hA
    sets["A16"] = ra_mh[held(ra_mh) & (inset(ra_mh, "msg_val") | inset(ra_mh, "msg_test"))
                        & ~inset(ra_mh, "msg_train")]
    sets["R0"] = ra[mist_ok & ~inset(ra, "msg_any") & ~inset(ra, "npl_any")]
    rng = np.random.default_rng(SEED)
    hl_pool = lib[held(lib) & inset(lib, "msg_test") & ~inset(lib, "msg_train") & ~inset(lib, "npl_train")
                  & ~inset(lib, "npl_val")]
    keys = np.sort(hl_pool.inchikey14.unique())
    print(f"[cohort] H_L pool after metric keys: {len(keys)} molecules")
    sets["H_L"] = hl_pool[hl_pool.inchikey14.isin(set(rng.choice(keys, N_HL, replace=False)))]
    l_pool = lib[~inset(lib, "msg_any") & ~inset(lib, "npl_any")]
    keys = np.sort(l_pool.inchikey14.unique())
    sets["L56"] = l_pool[l_pool.inchikey14.isin(set(np.random.default_rng(SEED).choice(keys, N_L56,
                                                                                       replace=False)))]
    cnp = ra_mh[inset(ra_mh, "npl_train")]
    keys = np.sort(cnp.inchikey14.unique())
    sets["C_np"] = cnp[cnp.inchikey14.isin(set(np.random.default_rng(SEED).choice(keys, N_CNP,
                                                                                  replace=False)))]
    old = pd.read_csv(OLD_COHORT)
    sets["C_msg"] = ra_mh[ra_mh.inchikey14.isin(set(old.loc[old.group == "control", "inchikey14"]))]

    parts = []
    for name, df in sets.items():
        best = best_spectrum(meta, df.groupby("inchikey14").groups)
        best["set"] = name
        parts.append(best)
    coh = pd.concat(parts, ignore_index=True).rename(columns={"key": "inchikey14"})
    first = meta.loc[coh["row"]]
    for c in ["canon", "normalized_smiles", "formula", "adduct", "precursor_mz", "instrument_type", "ingest_lib"]:
        coh[c] = first[c].to_numpy()
    coh["msg_fold"] = np.select([coh.inchikey14.isin(ks["msg_train"]), coh.inchikey14.isin(ks["msg_val"]),
                                 coh.inchikey14.isin(ks["msg_test"])], ["train", "val", "test"], "none")
    msg = pd.read_parquet(out / "msg_keys.parquet")
    npl = pd.read_parquet(out / "npl_keys.parquet")
    q = coh["normalized_smiles"].tolist()
    coh["near_msg_train"] = nearest(msg.loc[msg.fold == "train", "smiles"].unique().tolist(), q)
    coh["near_npl_train"] = nearest(npl.loc[npl.split == "train", "smiles"].unique().tolist(), q)
    coh.to_parquet(out / "cohort.parquet")
    print(coh.groupby("set").agg(n=("inchikey14", "size"), n_annot_med=("n_annot", "median")))
    if (coh.loc[coh.set.isin(["H_A", "H_L"]), "n_annot"] == 0).any():
        print("[cohort] WARNING: some H molecules have no annotated peak")


# ---------------------------------------------------------------- inference
def predict(model, max_peaks, rows: pd.DataFrame) -> np.ndarray:
    """One probability vector per row (NaN row when the spectrum cannot be annotated)."""
    out = np.full((len(rows), 4096), np.nan, dtype=np.float32)
    for i, r in enumerate(rows.itertuples(index=False)):
        tree = mist_view.annotate(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz), r.adduct,
                                  r.formula)
        if tree is None:
            continue
        with torch.no_grad():
            probs, _ = model(mist_view.collate([mist_view.featurize(tree, max_peaks)]))
        out[i] = probs[0].cpu().numpy()
    return out


def predict_compact(model, cache: Path, idx: np.ndarray) -> np.ndarray:
    d = sorted(glob.glob(str(cache / "part_*")))[0]
    arr = {k: np.load(f"{d}/{k}.npy", mmap_mode="r") for k in
           ("form_vec", "ion_vec", "intens", "peak_type", "lengths", "instruments")}
    out = np.zeros((len(idx), 4096), dtype=np.float32)
    for j, i in enumerate(idx):
        n = int(arr["lengths"][i])
        batch = {"types": torch.from_numpy(np.asarray(arr["peak_type"][i][:n], dtype=np.int64))[None],
                 "form_vec": torch.from_numpy(np.asarray(arr["form_vec"][i][:n], dtype=np.float32))[None],
                 "ion_vec": torch.from_numpy(np.asarray(arr["ion_vec"][i][:n], dtype=np.float32))[None],
                 "intens": torch.from_numpy(np.asarray(arr["intens"][i][:n], dtype=np.float32))[None],
                 "names": ["spec"], "num_peaks": torch.tensor([n]),
                 "instruments": torch.from_numpy(np.asarray(arr["instruments"][i:i + 1], dtype=np.float32))}
        with torch.no_grad():
            out[j] = model(batch)[0][0].numpy()
    return out


def compact_truth(cache: Path, idx: np.ndarray) -> np.ndarray:
    d = sorted(glob.glob(str(cache / "part_*")))[0]
    fp = np.load(f"{d}/fingerprints.npy", mmap_mode="r")[idx]
    return np.unpackbits(fp, axis=1, bitorder="little")[:, :4096].astype(bool)


def stage_check(out: Path) -> None:
    res = {}
    # 1. old encoder on the 2026-10-22 cohort (20 unseen), rows as given there
    old = pd.read_csv(OLD_COHORT)
    unseen = old[old.group == "unseen"].reset_index(drop=True)
    spectra = data.load_rows_by_position(TRAIN, unseen["row"].tolist(), columns=SPEC_COLS)
    rows = spectra.loc[unseen["row"]].reset_index(drop=True)
    rows["formula"] = unseen["formula"]
    model = mist_view.load_encoder(ENCODERS["old"][0])
    p = predict(model, None, rows)
    tans = [tanimoto(p[i] >= HALF, morgan(s)) for i, s in enumerate(unseen["smiles"])]
    res["old_on_1022_unseen_t05"] = float(np.mean(tans))
    print(f"[check] old encoder, 2026-10-22 unseen, t=0.5: {res['old_on_1022_unseen_t05']:.3f} (expect 0.702)")

    # 2. our featurisation vs MIST compact caches, same spectra, same fixed threshold
    rng = np.random.default_rng(SEED)
    msg = pd.read_csv(MSG_TSV, sep="\t")
    d = sorted(glob.glob(str(COMPACT / "msg/test/part_*")))[0]
    names = np.load(f"{d}/names.npy")
    ids = np.array([n.split("_collision")[0] for n in names])
    pick = rng.choice(len(ids), 100, replace=False)
    m = msg.set_index("identifier").loc[ids[pick]].reset_index()
    rows = pd.DataFrame({"ms2_mzs": m["mzs"].map(lambda s: np.array(s.split(","), float)),
                         "ms2_normalized_intensities": m["intensities"].map(lambda s: np.array(s.split(","), float)),
                         "precursor_mz": m["precursor_mz"], "adduct": m["adduct"], "formula": m["formula"]})
    truth = compact_truth(COMPACT / "msg/test", pick)
    res.update(compare("msg_noaug", rows, COMPACT / "msg/test", pick, truth))

    import h5py
    d = sorted(glob.glob(str(COMPACT / "canopus/test/part_*")))[0]
    names = np.load(f"{d}/names.npy")
    specs = np.array([n.split("_collision")[0] for n in names])
    pick = rng.choice(len(specs), 100, replace=False)
    recs = []
    with h5py.File(NPL_SPECS) as f:
        for s in specs[pick]:
            text = f[f"{s}.ms"][()]
            text = (text[0] if hasattr(text, "__len__") and not isinstance(text, bytes) else text)
            recs.append(parse_ms(text.decode() if isinstance(text, bytes) else str(text)))
    rows = pd.DataFrame(recs)
    truth = compact_truth(COMPACT / "canopus/test", pick)
    res.update(compare("canopus_noaug", rows, COMPACT / "canopus/test", pick, truth))
    json.dump(res, open(out / "check.json", "w"), indent=1)


def parse_ms(text: str) -> dict:
    """A SIRIUS .ms record -> one row; all collision energies concatenated (process_spec_file merges by m/z)."""
    meta, peaks = {}, []
    for line in text.splitlines():
        if line.startswith(">") and " " in line:
            k, v = line[1:].split(" ", 1)
            meta[k] = v.strip()
        elif line and line[0].isdigit():
            mz, it = line.split()[:2]
            peaks.append((float(mz), float(it)))
    peaks = np.array(peaks)
    return {"ms2_mzs": peaks[:, 0], "ms2_normalized_intensities": peaks[:, 1] / peaks[:, 1].max(),
            "precursor_mz": float(meta["parentmass"]), "adduct": meta["ionization"], "formula": meta["formula"]}


def compare(name: str, rows: pd.DataFrame, cache: Path, pick: np.ndarray, truth: np.ndarray) -> dict:
    path, max_peaks, loader = ENCODERS[name]
    model = loader(path)
    ours = predict(model, max_peaks, rows)
    ref = predict_compact(model, cache, pick)
    ok = ~np.isnan(ours).any(1)
    out = {}
    for t in (GEN_THRESHOLD, HALF):
        a = np.mean([tanimoto(ours[i] >= t, truth[i]) for i in np.flatnonzero(ok)])
        b = np.mean([tanimoto(ref[i] >= t, truth[i]) for i in np.flatnonzero(ok)])
        out[f"{name}_t{t}_ours"], out[f"{name}_t{t}_compact"] = float(a), float(b)
        print(f"[check] {name} t={t}: ours {a:.3f} vs compact {b:.3f} (diff {a - b:+.3f}, n={ok.sum()}, "
              f"must be within 0.03)")
    out[f"{name}_n"] = int(ok.sum())
    return out


def check_passed(out: Path) -> None:
    """The sheet's equivalence checks must hold before any measurement is read."""
    c = json.load(open(out / "check.json"))
    bad = []
    if abs(c["old_on_1022_unseen_t05"] - 0.702) > 0.01:
        bad.append(f"old encoder {c['old_on_1022_unseen_t05']:.3f} vs 0.702")
    for name in DECIDING:
        for t in (GEN_THRESHOLD, HALF):
            d = c[f"{name}_t{t}_ours"] - c[f"{name}_t{t}_compact"]
            if abs(d) > 0.03:
                bad.append(f"{name} t={t} ours-compact {d:+.3f}")
    if bad:
        raise SystemExit("[measure] equivalence checks failed, investigate before measuring: " + "; ".join(bad))


def stage_measure(out: Path) -> None:
    check_passed(out)
    coh = pd.read_parquet(out / "cohort.parquet")
    spectra = data.load_rows_by_position(TRAIN, coh["row"].unique().tolist(), columns=SPEC_COLS)
    rows = spectra.loc[coh["row"]].reset_index(drop=True)
    rows["formula"] = coh["formula"].to_numpy()
    truth = np.stack([morgan(s) for s in coh["normalized_smiles"]])
    res = coh[["set", "inchikey14", "msg_fold", "near_msg_train", "near_npl_train", "n_annot"]].copy()
    for t in (GEN_THRESHOLD, HALF):  # blind floor: leave-one-out bit frequency within the set
        col = np.full(len(coh), np.nan)
        for s, idx in coh.groupby("set").groups.items():
            idx = np.asarray(idx)
            freq = truth[idx].sum(0)
            for i in idx:
                col[i] = tanimoto((freq - truth[i]) / max(len(idx) - 1, 1) >= t, truth[i])
        res[f"blind_t{t}"] = col
    for name, (path, max_peaks, loader) in ENCODERS.items():
        p = predict(loader(path), max_peaks, rows)
        np.save(out / f"probs_{name}.npy", p.astype(np.float16))
        for t in (GEN_THRESHOLD, HALF):
            res[f"{name}_t{t}"] = [np.nan if np.isnan(p[i]).any() else tanimoto(p[i] >= t, truth[i])
                                   for i in range(len(coh))]
        print(f"[measure] {name} done")
    res.to_parquet(out / "results.parquet")


def stage_report(out: Path) -> None:
    res = pd.read_parquet(out / "results.parquet")
    res["H"] = res["set"].isin(["H_A", "H_L"])
    views = {"H": res[res.H], "H_A": res[res.set == "H_A"], "H_A_test": res[(res.set == "H_A") & (res.msg_fold == "test")],
             "H_L": res[res.set == "H_L"], "H_near<0.8": res[res.H & (res[["near_msg_train", "near_npl_train"]].max(1) < 0.8)],
             "A16": res[res.set == "A16"], "R0": res[res.set == "R0"], "L56": res[res.set == "L56"],
             "C_msg": res[res.set == "C_msg"], "C_np": res[res.set == "C_np"]}
    summary = {}
    lines = []
    for v, df in views.items():
        row = {"n": len(df), "blind_t0.187": float(df["blind_t0.187"].mean()) if len(df) else None}
        for name in ENCODERS:
            col = df[f"{name}_t{GEN_THRESHOLD}"]
            row[name] = float(col.mean()) if col.notna().any() else None
            row[f"{name}_share065"] = float((col >= 0.65).mean()) if col.notna().any() else None
            row[f"{name}_t0.5"] = float(df[f"{name}_t{HALF}"].mean()) if col.notna().any() else None
        summary[v] = row
        lines.append(f"{v:12s} n={len(df):3d} blind={row['blind_t0.187'] or 0:.3f} " + " ".join(
            f"{n}={row[n]:.3f}" if row[n] is not None else f"{n}=NA" for n in ENCODERS))
    print("\n".join(lines))
    blind_h = summary["H"]["blind_t0.187"]
    gate = {n: summary[OWN_CONTROLS[n]][n] for n in ENCODERS}
    passing = [n for n in DECIDING if gate[n] is not None and gate[n] >= 0.5
               and summary["H"][n] is not None and summary["H"][n] - blind_h >= 0.20]
    for n in ENCODERS:
        print(f"[gate] {n}: own controls {OWN_CONTROLS[n]} mean {gate[n]:.3f} "
              f"({'OK' if gate[n] >= 0.5 else 'PIPELINE STOP: investigate'})")
    verdict = (f"PASS -> step 2 with {passing}" if passing else
               "FAIL -> FRIGID line closed (fail 2 of 2)")
    print(f"RULE step 1: blind(H)={blind_h:.3f}; noaug advantage " + ", ".join(
        f"{n} {summary['H'][n] - blind_h:+.3f}" for n in DECIDING) + f" (bar +0.20) -> {verdict}")
    json.dump({"summary": summary, "gate": gate, "passing": passing, "verdict": verdict},
              open(out / "report.json", "w"), indent=1)


STAGES = {"keys": ("msg_keys.parquet", stage_keys), "cohort": ("cohort.parquet", stage_cohort),
          "check": ("check.json", stage_check), "measure": ("results.parquet", stage_measure),
          "report": ("report.json", stage_report)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=[*STAGES, "all"])
    ap.add_argument("--out", type=Path, default=ROOT / "data/processed/frigid_new_encoder")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    for name in (STAGES if a.stage == "all" else [a.stage]):
        target, fn = STAGES[name]
        if (a.out / target).exists() and not a.force and name != "report":
            print(f"[{name}] {target} exists, skipped")
            continue
        fn(a.out)


if __name__ == "__main__":
    main()
