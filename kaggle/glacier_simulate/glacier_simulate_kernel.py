"""Simulate [M+H]+ MS/MS spectra with GLACIER (public MassSpecGym checkpoint) for the candidate structures of
report A / B.

Experiment sheet docs/research/2026-10-13-glacier-premise-sheet.md. Not a submission kernel: it needs internet
(clones github.com/coleygroup/ms-pred, MIT, installs its environment with uv and downloads the checkpoint the
ms-pred README links to) and a GPU. The candidate list is the one of the ICEBERG run of 2026-10-05
(dataset alherma7/casmi2026-iceberg-inputs, candidates.tsv).

LIMIT = 1000 is a timing run (first 1,000 structures of a fixed shuffle); LIMIT = None simulates everything.
Each structure is simulated at every collision energy below; the top 100 peaks are kept. Output:
/kaggle/working/glacier_spectra_<part>.parquet (inchikey14, adduct, energy, mzs, intensities), skipped.tsv and
timing.json. Parts are written as the run advances and the structures go in a fixed shuffle, so a run that stops at
BUDGET_HOURS leaves an unbiased subset. The run fails loudly if the spectra come out empty.
"""
import hashlib
import json
import os
import subprocess
import sys
import textwrap
import time
import zipfile
from pathlib import Path

LIMIT = None  # structures; None = all
ADDUCT = "[M+H]+"  # the MassSpecGym checkpoint only knows positive mode; the public notebooks use [M+H]+ only
ENERGIES = (20.0, 40.0, 60.0)  # eV, as the ICEBERG run
INSTRUMENT = "QTOF"
BATCH_SIZE = 24  # spectra; a multiple of len(ENERGIES), so a structure's energies share a batch (one featurization).
# Small on purpose: one molecule of N heavy atoms is N * N * 10 * 28 floats of graph input (11 MB at N = 100)
CHUNK = 2000  # structures sorted by size together (less padding) inside the fixed shuffle
TOP_PEAKS = 100
BUDGET_HOURS = 3.0  # whole kernel, environment included
MS_PRED_COMMIT = "708148c2a8eb0c32120644436fefd2fe90cd2214"  # the commit of kaggle/iceberg_env_build
CHECKPOINT_URL = ("https://www.dropbox.com/scl/fo/ta99j0mp1w7qzek5zvy3w/AFCLQNO8W2EP7ZDMOj9nxWI"
                  "?rlkey=563zxtyvvhwfu1uyz6n10n2ui&st=k8km33p3&dl=1")  # folder linked from the ms-pred README
CHECKPOINT_SHA256 = "5a47cecca707d3abd5a49c7dbac99d100aa2a586d5d4f848f1e8e35140d7db11"  # best.ckpt on 2026-10-13

WORK = Path("/kaggle/working")
REPO = WORK / "ms-pred"

DRIVER = textwrap.dedent('''
    import json, os, sys, time, traceback
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import torch
    from rdkit import Chem, RDLogger
    from torch.utils.data import DataLoader

    from ms_pred.common import chem_utils
    from ms_pred.glacier import predict_smis_joint as glacier_predict
    from ms_pred.glacier import dataset as glacier_dataset, joint_model

    RDLogger.DisableLog("rdApp.*")
    cfg = json.loads(Path(sys.argv[1]).read_text())
    out_dir, t0 = Path(cfg["out_dir"]), time.time()
    deadline = t0 + cfg["budget_hours"] * 3600
    adduct, batch_size = cfg["adduct"], cfg["batch_size"]

    cand = pd.read_csv(cfg["candidates"], sep="\\t")
    cand = cand.sample(frac=1.0, random_state=0).reset_index(drop=True)  # fixed shuffle: mixes molecule sizes
    if cfg["limit"]:
        cand = cand.iloc[: cfg["limit"]]

    valid, structures, skipped = set(chem_utils.VALID_ATOM_NUM), [], []
    for key, smi, mass in zip(cand["inchikey14"], cand["smiles"], cand["neutral_mass"]):
        mol = Chem.MolFromSmiles(smi)
        reason = None
        if mol is None:
            reason = "unparsable"
        elif "." in smi:
            reason = "several fragments"
        elif mass > 1500:
            reason = "mass > 1500"
        elif any(a.GetAtomicNum() not in valid for a in mol.GetAtoms()):
            reason = "element"
        elif Chem.GetFormalCharge(mol) != 0:
            reason = "charged"
        else:
            mol = Chem.RemoveHs(mol)
            if mol.GetNumAtoms() > 100:
                reason = "more than 100 heavy atoms"
        if reason:
            skipped.append((key, reason))
            continue
        structures.append((mol.GetNumAtoms(), Chem.MolToSmiles(mol), key))
    entries = []  # (smiles, name, collision energy, adduct, instrument, remark), the tuples ms-pred's dataset reads
    for start in range(0, len(structures), cfg["chunk"]):
        for _, smi, key in sorted(structures[start: start + cfg["chunk"]]):
            entries += [(smi, key, float(energy), adduct, cfg["instrument"], key) for energy in cfg["energies"]]
    print(f"{len(cand):,} structures, {len(skipped):,} skipped, {len(entries):,} spectra to simulate", flush=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = joint_model.JointModel.load_from_checkpoint(cfg["checkpoint"], map_location="cpu")
    model.eval()
    model.freeze()
    processor = glacier_dataset.TreeProcessor(pe_embed_k=model.pe_embed_k, root_encode="graphormer",
                                              embed_elem_group=model.embed_elem_group,
                                              multi_hop_max_dist=model.multi_hop_max_dist)
    workers = max(os.cpu_count() or 1, 1)
    print(f"device {device}, {workers} featurization workers, hyper-parameters: embed_instrument "
          f"{model.embed_instrument}, pe_embed_k {model.pe_embed_k}", flush=True)

    def loader_from(position, n_workers):
        data = glacier_predict.GraphormerFeatDataset(entries[position:], tree_processor=processor,
                                                     sort_for_batching=False, feat_cache_size=64)
        kwargs = dict(batch_size=batch_size, shuffle=False, collate_fn=glacier_predict.collate_predict,
                      num_workers=n_workers)
        if n_workers:
            kwargs.update(multiprocessing_context="fork", prefetch_factor=2, persistent_workers=False, pin_memory=False)
        return DataLoader(data, **kwargs)

    def spectra_of(batch):
        batch = glacier_predict._batch_to_device(batch, device)
        res = model.predict_inten_frag_batch_sparse(batch, cfg["top_peaks"])
        rows = []
        for i, key in enumerate(batch["pred_names"]):
            count = int(res["counts"][i])
            mz, intensity = res["masses"][i, :count], res["intens"][i, :count]
            keep = intensity > 0
            mz, intensity = mz[keep], intensity[keep]
            order = np.argsort(mz)
            rows.append({"inchikey14": key, "adduct": batch["adduct_strs"][i], "energy": float(batch["ces"][i]),
                         "mzs": mz[order].astype(np.float32), "intensities": intensity[order].astype(np.float32)})
        return rows

    def one_by_one(batch_entries):
        """A failing batch is redone spectrum by spectrum in this process, so one bad molecule costs its spectra."""
        rows = []
        for entry in batch_entries:
            try:
                data = glacier_predict.GraphormerFeatDataset([entry], tree_processor=processor,
                                                             sort_for_batching=False, feat_cache_size=0)
                rows += spectra_of(glacier_predict.collate_predict([data[0]]))
            except Exception as exc:  # noqa: BLE001
                if device != "cpu":
                    torch.cuda.empty_cache()
                skipped.append((entry[1], f"{entry[2]:g} eV: {type(exc).__name__}: {str(exc)[:120]}"))
        return rows

    rows, part, written, position, restarts, peaks, stopped, at_start = [], 0, 0, 0, 0, [], False, 0

    def flush():
        global rows, part, written
        if rows:
            pd.DataFrame(rows).to_parquet(out_dir / f"glacier_spectra_{part:03d}.parquet", index=False)
            written += len(rows)
            part += 1
            rows = []

    while position < len(entries) and not stopped:
        done_here, iterator = 0, None
        try:
            iterator = iter(loader_from(position, workers))  # forks the CPU-only workers
            model.to(device)
            for batch in iterator:
                new = spectra_of(batch)
                rows += new
                done_here += 1
                done = position + min(done_here * batch_size, len(entries) - position)
                if len(peaks) < 2000:
                    peaks += [len(r["mzs"]) for r in new]
                    if len(peaks) >= 2000 and np.median(peaks) < 3:
                        raise SystemExit(f"GLACIER returns empty spectra: median peaks {np.median(peaks)}")
                if len(rows) >= 20000:
                    flush()
                if done_here % 50 == 0:
                    rate = done / (time.time() - t0)
                    print(f"{done:,}/{len(entries):,} spectra, {rate:.1f} per second, "
                          f"{(len(entries) - done) / max(rate, 1e-9) / 3600:.2f} h left, "
                          f"median peaks {int(np.median(peaks))}", flush=True)
                if time.time() > deadline:
                    print(f"budget reached at {done:,} of {len(entries):,} spectra", flush=True)
                    stopped = True
                    break
            position += done_here * batch_size
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001
            failed_at = position + done_here * batch_size
            print(f"batch at {failed_at:,} failed ({type(exc).__name__}: {str(exc)[:200]}); redoing it one by one",
                  flush=True)
            if restarts < 3:
                traceback.print_exc()
            del iterator
            if device != "cpu":
                torch.cuda.empty_cache()
            rows += one_by_one(entries[failed_at: failed_at + batch_size])
            position = failed_at + batch_size
            restarts += 1
            at_start = at_start + 1 if done_here == 0 else 0
            if at_start >= 3 and workers:  # the loader itself does not work here (shared memory?): featurize in process
                print("three loaders in a row failed on their first batch: continuing without worker processes", flush=True)
                workers = 0
            if restarts >= 2 and not rows and not written:
                raise SystemExit("the first batches fail and nothing could be simulated one by one: the setup is wrong")
            if restarts > 300:
                raise SystemExit("more than 300 failing batches: something is wrong with the setup")
    flush()
    done = min(position, len(entries))
    seconds = time.time() - t0
    pd.DataFrame(skipped, columns=["inchikey14", "reason"]).to_csv(out_dir / "skipped.tsv", sep="\\t", index=False)
    (out_dir / "timing_driver.json").write_text(json.dumps(
        {"structures": int(len(cand)), "requested": len(entries), "done": done, "written": written,
         "skipped": len(skipped), "failing_batches": restarts, "stopped_by_budget": stopped, "seconds": seconds,
         "per_second": done / seconds, "median_peaks": float(np.median(peaks)) if peaks else None, "device": device,
         "gpu": torch.cuda.get_device_name(0) if device != "cpu" else None, "workers": workers}))
    print(f"wrote {written:,} spectra in {seconds / 60:.1f} min ({restarts} failing batches)", flush=True)
    if not stopped and written < 0.9 * len(entries):
        raise SystemExit(f"only {written:,} of {len(entries):,} spectra written")
''')


def sh(cmd, **kwargs):
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, **kwargs)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    try:
        run()
    finally:
        subprocess.run(f"rm -rf {REPO} {WORK / 'glacier_ckpt'}", shell=True)  # keep the output small


def run():
    t0 = time.time()
    inputs = next(p.parent for p in Path("/kaggle/input").rglob("candidates.tsv"))
    print("inputs:", sorted(p.name for p in inputs.iterdir()), flush=True)
    sh("nvidia-smi -L || true; nproc; free -g | head -2; df -h /dev/shm | tail -1")

    ckpt_dir = WORK / "glacier_ckpt"
    ckpt_dir.mkdir(exist_ok=True)
    sh(f"curl -sSL --fail -o {ckpt_dir / 'glacier.zip'} \"{CHECKPOINT_URL}\"")
    with zipfile.ZipFile(ckpt_dir / "glacier.zip") as archive:
        with archive.open("best.ckpt") as src, open(ckpt_dir / "best.ckpt", "wb") as dst:
            for block in iter(lambda: src.read(1 << 20), b""):
                dst.write(block)
    found = sha256(ckpt_dir / "best.ckpt")
    print("checkpoint sha256", found, flush=True)
    if found != CHECKPOINT_SHA256:
        sys.exit(f"the GLACIER checkpoint changed: expected {CHECKPOINT_SHA256}")

    sh("pip install -q uv")
    sh(f"git clone -q https://github.com/coleygroup/ms-pred.git {REPO}")
    if MS_PRED_COMMIT:
        sh(f"git checkout -q {MS_PRED_COMMIT}", cwd=REPO)
    sh("git rev-parse HEAD", cwd=REPO)
    # Kaggle's Python (3.13) has no torchdata wheel; uv fetches its own 3.11 for the environment.
    sh("uv sync --python 3.11 --extra cu124", cwd=REPO)
    sh("uv pip install pyarrow", cwd=REPO)
    python = REPO / ".venv/bin/python"
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"), CUDA_VISIBLE_DEVICES="0")
    sh(f"{python} -c \"import torch, dgl, LinSATNet, pygmtools; print('torch', torch.__version__, 'cuda', "
       f"torch.cuda.is_available(), 'dgl', dgl.__version__)\"", env=env)
    print(f"environment ready in {(time.time() - t0) / 60:.1f} min", flush=True)

    cfg = {"candidates": str(inputs / "candidates.tsv"), "checkpoint": str(ckpt_dir / "best.ckpt"), "limit": LIMIT,
           "adduct": ADDUCT, "energies": ENERGIES, "instrument": INSTRUMENT, "batch_size": BATCH_SIZE, "chunk": CHUNK,
           "top_peaks": TOP_PEAKS, "out_dir": str(WORK), "budget_hours": BUDGET_HOURS - (time.time() - t0) / 3600}
    (WORK / "driver.py").write_text(DRIVER)
    (WORK / "config.json").write_text(json.dumps(cfg))
    code = subprocess.run(f"{python} {WORK / 'driver.py'} {WORK / 'config.json'}", shell=True, cwd=REPO, env=env).returncode

    driver = WORK / "timing_driver.json"
    timing = json.loads(driver.read_text()) if driver.exists() else {}
    with open(inputs / "candidates.tsv") as fh:
        total = (sum(1 for _ in fh) - 1) * len(ENERGIES)
    summary = {"exit_code": code, "all_candidates_spectra": total, "checkpoint_sha256": found,
               "ms_pred_commit": MS_PRED_COMMIT, "adduct": ADDUCT, "energies": ENERGIES, "instrument": INSTRUMENT,
               "kernel_minutes": (time.time() - t0) / 60, **timing}
    (WORK / "timing.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    if code:
        sys.exit(1)


if __name__ == "__main__":
    main()
