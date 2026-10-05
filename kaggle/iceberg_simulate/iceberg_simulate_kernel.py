"""Simulate MS/MS spectra with ICEBERG 2.1 (MassSpecGym checkpoint) for the candidate structures of report A / B.

Experiment sheet docs/research/2026-10-05-iceberg-experiment-sheet.md, step 1. Not a submission kernel: it needs
internet (clones github.com/coleygroup/ms-pred, MIT, and installs its environment with uv) and a GPU.

LIMIT = 1000 is the timing run (first 1,000 structures of a fixed shuffle); LIMIT = None simulates everything.
Each structure is simulated for every (adduct, collision energy) below; the top 100 peaks are kept. Output:
/kaggle/working/iceberg_spectra_<shard>.parquet (inchikey14, adduct, energy, mzs, intensities), skipped_<shard>.tsv
and timing.json. The run stops cleanly at BUDGET_HOURS and writes what it has.
"""
import json
import subprocess
import sys
import textwrap
import time
from pathlib import Path

LIMIT = None  # structures; None = all (1000 = timing run: 63 spectra per second on T4 x2, 2026-10-05)
ADDUCTS = ("[M+H]+", "[M-H]-")
ENERGIES = (20.0, 40.0, 60.0)  # eV
INSTRUMENT = "QTOF"
BATCH_SIZE = 32
BUDGET_HOURS = 8.0
MS_PRED_COMMIT = None  # None = main at run time (the commit is printed); set a hash to pin

WORK = Path("/kaggle/working")
REPO = WORK / "ms-pred"

DRIVER = textwrap.dedent('''
    import json, sys, time
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import torch
    from rdkit import Chem, RDLogger

    import ms_pred.common as common
    from ms_pred.iceberg import gen_model, inten_model, joint_model

    RDLogger.DisableLog("rdApp.*")
    cfg = json.loads(Path(sys.argv[1]).read_text())
    shard, n_shards = int(sys.argv[2]), int(sys.argv[3])
    out_dir, t0 = Path(cfg["out_dir"]), time.time()
    deadline = t0 + cfg["budget_hours"] * 3600

    cand = pd.read_csv(cfg["candidates"], sep="\\t")
    cand = cand.sample(frac=1.0, random_state=0).reset_index(drop=True)  # fixed shuffle: mixes molecule sizes
    if cfg["limit"]:
        cand = cand.iloc[: cfg["limit"]]
    cand = cand.iloc[shard::n_shards]

    valid, entries, skipped = set(common.VALID_ELEMENTS), [], []
    for key, smi, mass in zip(cand["inchikey14"], cand["smiles"], cand["neutral_mass"]):
        mol = Chem.MolFromSmiles(smi)
        reason = None
        if mol is None:
            reason = "unparsable"
        elif "." in smi:
            reason = "several fragments"
        elif mass > 1500:
            reason = "mass > 1500"
        elif any(a.GetSymbol() not in valid for a in mol.GetAtoms()):
            reason = "element"
        elif Chem.GetFormalCharge(mol) != 0:
            reason = "charged"
        if reason:
            skipped.append((key, reason))
            continue
        canonical = Chem.MolToSmiles(mol)
        for adduct in cfg["adducts"]:
            for energy in cfg["energies"]:
                entries.append((key, canonical, adduct, float(energy), float(mass) + common.ion2mass[adduct]))
    print(f"[shard {shard}] {len(cand):,} structures, {len(skipped):,} skipped, {len(entries):,} spectra to simulate", flush=True)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    # The official ms-pred checkpoints pickle a pathlib path, which torch >= 2.6 refuses under weights_only=True.
    model = joint_model.JointModel(
        gen_model_obj=gen_model.FragGNN.load_from_checkpoint(cfg["gen"], weights_only=False),
        inten_model_obj=inten_model.IntenGNN.load_from_checkpoint(cfg["inten"], weights_only=False))
    model.eval()
    model.freeze()
    model.to(device)

    def simulate(batch):
        keys, smis, adducts, energies, precursors = zip(*batch)
        out = model.predict_mol(list(smis), precursor_mz=list(precursors), collision_eng=list(energies),
                                adduct=list(adducts), instrument=[cfg["instrument"]] * len(batch), threshold=0.0,
                                device=device, max_nodes=100, canonical_root_smi=True, binned_out=False)
        rows = []
        for key, adduct, energy, spec in zip(keys, adducts, energies, out["spec"]):
            spec = spec.detach().cpu().numpy()
            spec = spec[spec[:, 1] > 0]
            spec = spec[np.argsort(spec[:, 1])[::-1][:100]]
            spec = spec[np.argsort(spec[:, 0])]
            rows.append({"inchikey14": key, "adduct": adduct, "energy": energy,
                         "mzs": spec[:, 0].astype(np.float32), "intensities": spec[:, 1].astype(np.float32)})
        return rows

    def simulate_safely(batch):
        """A failing batch is split in halves down to single spectra, so one bad molecule costs one spectrum."""
        try:
            with torch.no_grad():
                return simulate(batch)
        except Exception as exc:  # noqa: BLE001
            if device != "cpu":
                torch.cuda.empty_cache()
            if len(batch) == 1:
                skipped.append((batch[0][0], f"{batch[0][2]} {batch[0][3]:g} eV: {type(exc).__name__}: {str(exc)[:120]}"))
                return []
            half = len(batch) // 2
            return simulate_safely(batch[:half]) + simulate_safely(batch[half:])

    rows, done, size = [], 0, cfg["batch_size"]
    for start in range(0, len(entries), size):
        if time.time() > deadline:
            print(f"[shard {shard}] budget reached at {done:,} of {len(entries):,} spectra", flush=True)
            break
        rows += simulate_safely(entries[start: start + size])
        done = min(start + size, len(entries))
        if (start // size) % 25 == 0:
            rate = done / (time.time() - t0)
            print(f"[shard {shard}] {done:,}/{len(entries):,} spectra, {rate:.1f} per second, "
                  f"{(len(entries) - done) / max(rate, 1e-9) / 3600:.2f} h left", flush=True)
    seconds = time.time() - t0
    pd.DataFrame(rows).to_parquet(out_dir / f"iceberg_spectra_{shard}.parquet", index=False)
    pd.DataFrame(skipped, columns=["inchikey14", "reason"]).to_csv(out_dir / f"skipped_{shard}.tsv", sep="\\t", index=False)
    (out_dir / f"timing_{shard}.json").write_text(json.dumps(
        {"shard": shard, "structures": int(len(cand)), "requested": len(entries), "done": done, "written": len(rows),
         "skipped": len(skipped), "seconds": seconds, "per_second": done / seconds, "device": device,
         "gpu": torch.cuda.get_device_name(0) if device != "cpu" else None}))
    print(f"[shard {shard}] wrote {len(rows):,} spectra in {seconds / 60:.1f} min", flush=True)
''')


def sh(cmd, **kwargs):
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, **kwargs)


def main():
    try:
        run()
    finally:
        subprocess.run(f"rm -rf {REPO}", shell=True)  # keep the kernel output small: spectra, skips, timings


def run():
    t0 = time.time()
    inputs = next(p.parent for p in Path("/kaggle/input").rglob("candidates.tsv"))
    print("inputs:", sorted(p.name for p in inputs.iterdir()), flush=True)
    sh("nvidia-smi -L || true")
    n_gpu = max(len(subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.strip().splitlines()), 1)

    sh("pip install -q uv")
    sh(f"git clone -q https://github.com/coleygroup/ms-pred.git {REPO}")
    if MS_PRED_COMMIT:
        sh(f"git checkout -q {MS_PRED_COMMIT}", cwd=REPO)
    sh("git rev-parse HEAD", cwd=REPO)
    # Kaggle's Python (3.13) has no torchdata wheel; uv fetches its own 3.11 for the environment.
    sh("uv sync --python 3.11 --extra cu124", cwd=REPO)
    sh("uv pip install pyarrow", cwd=REPO)
    python = REPO / ".venv/bin/python"
    sh(f"{python} -c \"import torch, dgl; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'dgl', dgl.__version__)\"")
    print(f"environment ready in {(time.time() - t0) / 60:.1f} min", flush=True)

    cfg = {"candidates": str(inputs / "candidates.tsv"), "gen": str(inputs / "iceberg_gen.ckpt"),
           "inten": str(inputs / "iceberg_inten.ckpt"), "limit": LIMIT, "adducts": ADDUCTS, "energies": ENERGIES,
           "instrument": INSTRUMENT, "batch_size": BATCH_SIZE, "out_dir": str(WORK),
           "budget_hours": BUDGET_HOURS - (time.time() - t0) / 3600}
    (WORK / "driver.py").write_text(DRIVER)
    (WORK / "config.json").write_text(json.dumps(cfg))
    procs = [subprocess.Popen(f"CUDA_VISIBLE_DEVICES={i} {python} {WORK / 'driver.py'} {WORK / 'config.json'} {i} {n_gpu}",
                              shell=True, cwd=REPO) for i in range(n_gpu)]
    codes = [p.wait() for p in procs]

    timings = [json.loads(p.read_text()) for p in sorted(WORK.glob("timing_*.json"))]
    rate = sum(t["per_second"] for t in timings)
    total = 0
    with open(inputs / "candidates.tsv") as fh:
        total = (sum(1 for _ in fh) - 1) * len(ADDUCTS) * len(ENERGIES)
    summary = {"exit_codes": codes, "gpus": n_gpu, "spectra_written": sum(t["written"] for t in timings),
               "spectra_per_second_all_gpus": rate, "all_candidates_spectra": total,
               "projected_hours_for_all": total / rate / 3600 if rate else None, "shards": timings}
    (WORK / "timing.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    if any(codes):
        sys.exit(1)


if __name__ == "__main__":
    main()
