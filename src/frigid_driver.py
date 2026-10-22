"""FRIGID generation for the submission (docs/research/2026-10-22-frigid-submission-feasibility-sheet.md, step 2).

Runs in a subprocess with FRIGID's environment (numpy 1.26), never imported by the pipeline. Same steps as FRIGID's
scripts/benchmark_spec2mol.py at d242a2c on one GPU (MIST encoder -> binarized fingerprint -> generate_with_formula_filter
with the token-length model, seed 42), but the models load once, the spectra go in the order of order.csv (FRIGID's
selector), a spectrum starts only if `--reserve` seconds are left before `--deadline` (unix time), and every result is
appended to proposals.csv at once (name, seconds, n_matched, proposals joined by "|", similarity order).

    python src/frigid_driver.py --repo R --inputs I --mist M --dlm D --token-model T --deadline UNIX --out P
"""
import argparse
import csv
import importlib.util
import random
import sys
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--mist", required=True)
    ap.add_argument("--dlm", required=True)
    ap.add_argument("--token-model", required=True)
    ap.add_argument("--deadline", type=float, required=True)
    ap.add_argument("--reserve", type=float, default=1200.0)  # > 1.5 x the slowest 10/150 spectrum of step 1
    ap.add_argument("--formula-matches", type=int, default=10)
    ap.add_argument("--max-attempts", type=int, default=150)
    ap.add_argument("--limit", type=int, default=None)  # commit run: a few spectra only
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("frigid_bench", args.repo / "scripts" / "benchmark_spec2mol.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)  # puts FRIGID's src/ on sys.path
    import numpy as np
    import torch
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    cfg = bench.load_config(str(args.repo / "configs" / "spec2mol_benchmark_msg.yaml"))
    d = args.inputs
    cfg["data"] = {"datadir": str(d), "labels_file": str(d / "labels.tsv"), "split_file": str(d / "split.tsv"),
                   "spec_folder": str(d / "spec_files"), "subform_folder": str(d / "subformulae" / "default_subformulae"),
                   "hf_cache_dir": None}
    cfg["mist_encoder"]["checkpoint"], cfg["dlm"]["checkpoint"] = args.mist, args.dlm
    cfg["formula_filter"]["n_required"], cfg["formula_filter"]["max_attempts"] = args.formula_matches, args.max_attempts
    import json

    import ngboost
    import sklearn

    built = json.loads(Path(args.token_model).with_name("token_model_versions.json").read_text())
    here = {"numpy": np.__version__, "sklearn": sklearn.__version__, "ngboost": ngboost.__version__}
    if built != here:  # the pickle must load with the versions it was built with (kaggle/frigid_np/frigid_np.py)
        raise RuntimeError(f"token model built with {built}, environment has {here}")
    token_model, token_features, is_ngboost = bench.load_token_model(args.token_model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    priority = {row["name"]: i for i, row in enumerate(csv.DictReader(open(d / "order.csv")))}
    if not priority:
        print("[frigid] no spectra to generate", flush=True)
        return
    _, split_data = bench.load_spec_data(cfg["data"], cfg["mist_encoder"], "test", shuffle=False)
    split_data = sorted(split_data, key=lambda pair: priority[pair[0].get_spec_name()])
    enc_cfg = cfg["mist_encoder"]
    featurizer = bench.get_paired_featurizer(
        spec_features="peakformula", mol_features="fingerprint", subform_folder=cfg["data"]["subform_folder"],
        fp_names=["morgan4096"], magma_modulo=enc_cfg.get("magma_modulo", 2048), cls_type=enc_cfg.get("cls_type", "ms1"),
        inten_transform=enc_cfg.get("inten_transform", "float"), inten_prob=enc_cfg.get("inten_prob", 0.1),
        remove_prob=enc_cfg.get("remove_prob", 0.5))
    dataset = bench.SpectraMolDataset(split_data, featurizer)
    encoder = bench.load_mist_encoder(enc_cfg, device)
    sampler = bench.load_dlm_sampler(cfg["dlm"], False)
    loader = bench.get_paired_loader(dataset, shuffle=False, batch_size=1, num_workers=0)
    gen, fp, filt = cfg["generation"], cfg["fingerprint"], cfg["formula_filter"]

    new_file = not args.out.exists()
    with open(args.out, "a", newline="") as fh:
        writer = csv.writer(fh)
        if new_file:
            writer.writerow(["name", "seconds", "n_matched", "proposals"])
            fh.flush()
        done = 0
        for idx, batch in enumerate(loader):
            if args.limit is not None and done >= args.limit:
                break
            if time.time() + args.reserve > args.deadline:
                print(f"[frigid] deadline: stopped after {done} spectra", flush=True)
                break
            t = time.time()
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            spec_obj, mol = split_data[idx]
            target_smiles = mol.get_smiles()
            formula = bench.normalize_formula(rdMolDescriptors.CalcMolFormula(Chem.MolFromSmiles(target_smiles)))
            with torch.no_grad():
                probs, _ = encoder(batch)
                probs = probs.cpu().numpy()[0]
            fp_bin = bench.binarize_fingerprint(probs, fp["threshold"])
            matched, _sims, _tot, _valid, n_matched, _counter, _last, _gen_time = bench.generate_with_formula_filter(
                sampler=sampler, fingerprint_array=fp_bin, target_formula=formula, target_smiles=target_smiles,
                n_required=filt["n_required"], max_attempts=filt["max_attempts"], batch_size=gen["batch_size"],
                softmax_temp=gen["softmax_temp"], randomness=gen["randomness"], fp_bits=fp["bits"],
                fp_radius=fp["radius"], token_model=token_model, token_features=token_features, is_ngboost=is_ngboost,
                sigma_lambda=3.0)
            writer.writerow([spec_obj.get_spec_name(), f"{time.time() - t:.1f}", n_matched, "|".join(matched)])
            fh.flush()
            done += 1
            print(f"[frigid] {spec_obj.get_spec_name()} {time.time() - t:.0f}s, {n_matched} formula matches",
                  flush=True)
    print(f"[frigid] finished: {done} spectra", flush=True)


if __name__ == "__main__":
    sys.exit(main())
