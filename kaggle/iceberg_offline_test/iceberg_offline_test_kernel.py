"""Does ICEBERG run in a kernel WITHOUT internet? (ICEBERG sheet 2026-10-08, step 1, installation check.)

Unpacks the environment built by kaggle/iceberg_env_build at the path it was built for, then simulates the first
N_STRUCTURES candidates of casmi2026-iceberg-inputs on the GPU, in a subprocess with the environment's own Python
(the submission kernel would do the same). Fails loudly: any missing piece stops the kernel with an error instead of
leaving the simulator silently off. Writes /kaggle/working/offline_test.json (setup and simulation timings).
"""
import json
import subprocess
import textwrap
import time
from pathlib import Path

N_STRUCTURES = 300
ADDUCTS = ("[M+H]+", "[M-H]-")
ENERGIES = (20.0, 40.0, 60.0)
ROOT = Path("/tmp/iceberg_env")  # the path kaggle/iceberg_env_build built the environment for
WORK = Path("/kaggle/working")

DRIVER = textwrap.dedent('''
    import json, sys, time
    import pandas as pd
    import torch
    from rdkit import Chem
    import ms_pred.common as common
    from ms_pred.iceberg import gen_model, inten_model, joint_model

    cfg = json.loads(open(sys.argv[1]).read())
    assert torch.cuda.is_available(), "no GPU visible from the ICEBERG environment"
    cand = pd.read_csv(cfg["candidates"], sep="\t").sample(frac=1.0, random_state=0).iloc[: cfg["n"]]
    valid, entries = set(common.VALID_ELEMENTS), []
    for key, smi, mass in zip(cand["inchikey14"], cand["smiles"], cand["neutral_mass"]):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or "." in smi or mass > 1500 or Chem.GetFormalCharge(mol) != 0 or any(a.GetSymbol() not in valid for a in mol.GetAtoms()):
            continue
        for adduct in cfg["adducts"]:
            for energy in cfg["energies"]:
                entries.append((Chem.MolToSmiles(mol), adduct, float(energy), float(mass) + common.ion2mass[adduct]))
    t0 = time.time()
    model = joint_model.JointModel(
        gen_model_obj=gen_model.FragGNN.load_from_checkpoint(cfg["gen"], weights_only=False),
        inten_model_obj=inten_model.IntenGNN.load_from_checkpoint(cfg["inten"], weights_only=False))
    model.eval(); model.freeze(); model.to("cuda:0")
    load_seconds, t1, peaks, failed = time.time() - t0, time.time(), 0, 0
    for start in range(0, len(entries), 32):
        smis, adducts, energies, precursors = zip(*entries[start: start + 32])
        try:
            with torch.no_grad():
                out = model.predict_mol(list(smis), precursor_mz=list(precursors), collision_eng=list(energies), adduct=list(adducts),
                                        instrument=["QTOF"] * len(smis), threshold=0.0, device="cuda:0", max_nodes=100,
                                        canonical_root_smi=True, binned_out=False)
            peaks += sum(int((s[:, 1] > 0).sum()) for s in out["spec"])
        except Exception as exc:  # noqa: BLE001
            failed += len(smis)
            print("batch failed:", type(exc).__name__, str(exc)[:200], flush=True)
    seconds = time.time() - t1
    print(json.dumps({"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "spectra": len(entries), "failed": failed,
                      "peaks": peaks, "model_load_seconds": load_seconds, "simulate_seconds": seconds,
                      "spectra_per_second_one_gpu": (len(entries) - failed) / seconds}))
''')


def sh(cmd, **kwargs):
    print(f"$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=True, **kwargs)


t0 = time.time()
tar = next(Path("/kaggle/input").rglob("iceberg_env.tar"))
inputs = next(p.parent for p in Path("/kaggle/input").rglob("candidates.tsv"))
print("environment:", tar, f"{tar.stat().st_size / 1e9:.1f} GB;", (tar.parent / "env.json").read_text(), flush=True)
sh("nvidia-smi -L")
sh(f"tar -xf {tar} -C {ROOT.parent}")
unpack_seconds = time.time() - t0
python = ROOT / "ms-pred/.venv/bin/python"
sh(f"{python} -c \"import torch, dgl; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'dgl', dgl.__version__)\"")
(WORK / "driver.py").write_text(DRIVER)
(WORK / "config.json").write_text(json.dumps({"candidates": str(inputs / "candidates.tsv"), "gen": str(inputs / "iceberg_gen.ckpt"),
                                              "inten": str(inputs / "iceberg_inten.ckpt"), "n": N_STRUCTURES,
                                              "adducts": ADDUCTS, "energies": ENERGIES}))
out = sh(f"{python} {WORK / 'driver.py'} {WORK / 'config.json'}", cwd=ROOT / "ms-pred", capture_output=True, text=True).stdout
print(out, flush=True)
result = json.loads(out.strip().splitlines()[-1])
result.update(unpack_seconds=unpack_seconds, total_seconds=time.time() - t0)
assert result["failed"] < 0.05 * result["spectra"] and result["peaks"] > 0, f"ICEBERG ran but did not simulate cleanly: {result}"
(WORK / "offline_test.json").write_text(json.dumps(result, indent=1))
print(json.dumps(result, indent=1), flush=True)
