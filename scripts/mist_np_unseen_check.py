"""Does MIST read natural products it never saw? (sheet docs/research/2026-10-21-mist-np-unseen-premise-sheet.md)

Report A molecules (enveda-np-examples, the test instrument) split by whether MassSpecGym's `train` fold (the
training set of mist_msg.pt) holds them. Per molecule: Tanimoto of MIST's predicted 4096-bit Morgan-r2 fingerprint
(the one FRIGID decodes) to the true one, (a) from one [M+H]+ spectrum with the most peaks (as FRIGID's input) and
(b) averaged over every usable spectrum; true formula. References: a fixed spectrum-blind fingerprint (leave-one-out
bit frequencies, best threshold) and our held-out FPNet single view on the same Morgan block.

Pipeline gate (sheet): the unseen block is printed only if, on the molecules MIST saw, MIST beats the best blind
fingerprint by >= 0.10 with CI > 0. `--exclude` (FRIGID data/exclude_inchikeys.csv = MassSpecGym + NPLIB1) adds the
reading without any molecule in that list or in MassSpecGym train (NPLIB1 contamination check).

    python scripts/mist_np_unseen_check.py --mist data/external/mist_dl/mist_msg.pt \
        --msg data/external/msg_dl/MassSpecGym.tsv --exclude data/external/frigid_dl/exclude_inchikeys.csv \
        [--fpnet models/fpnet/s_ctr_aug/best.pt] [--out <csv>]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import class2eval, config, data, evaluate, fpnet, mist_view  # noqa: E402

MORGAN_BITS = 4096
THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5)
SPEC_COLS = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "instrument_type",
             "ionization_mode", "collision_energy_ev"]


def tanimoto(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def topk(p: np.ndarray, k: int) -> np.ndarray:
    return np.isin(np.arange(MORGAN_BITS), np.argsort(-p)[:k])


def mist_probs(model, rows: pd.DataFrame, formula: str) -> np.ndarray | None:
    """Mean MIST probabilities over the rows' usable spectra (mist_view.molecule_predictions for one formula)."""
    return mist_view.molecule_predictions(model, rows, [formula]).get(formula)


def fpnet_morgan(logits: np.ndarray, bits: np.ndarray) -> np.ndarray:
    """Probabilities on the 4096 Morgan-r2 bits (fpnet_frigid_encoder_check.morgan_prob)."""
    p = np.zeros(MORGAN_BITS, dtype=np.float32)
    keep = bits < MORGAN_BITS
    p[bits[keep]] = 1.0 / (1.0 + np.exp(-logits[keep]))
    return p


def blind_scores(truth: dict, keys: list, pool_keys: list) -> dict:
    """{t: per-molecule Tanimoto of the fixed fingerprint 'bits set in >= t of the pool molecules other than this
    one'} for each threshold t."""
    mat = np.stack([truth[k] for k in pool_keys]).astype(np.int64)
    total, n = mat.sum(0), len(pool_keys)
    pos = {k: i for i, k in enumerate(pool_keys)}
    out = {}
    for t in THRESHOLDS:
        vals = []
        for k in keys:
            own = mat[pos[k]] if k in pos else 0
            m = n - (1 if k in pos else 0)
            vals.append(tanimoto(truth[k], (total - own) / m >= t))
        out[t] = np.array(vals)
    return out


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    lo, hi = evaluate.paired_bootstrap_ci(a - b, random_state=config.RANDOM_STATE)
    return {"mean": round(float((a - b).mean()), 4), "ci": (round(float(lo), 4), round(float(hi), 4)), "n": len(a)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mist", type=Path, required=True)
    parser.add_argument("--msg", type=Path, required=True, help="MassSpecGym.tsv (columns inchikey, fold)")
    parser.add_argument("--exclude", type=Path, default=None, help="FRIGID exclude_inchikeys.csv (column inchi)")
    parser.add_argument("--fpnet", type=Path, default=ROOT / "models/fpnet/s_ctr_aug/best.pt")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    torch.set_grad_enabled(False)

    report_a = sorted(json.loads((config.DATA_PROCESSED_DIR / "fpnet/cohorts.json").read_text())["report_a"])
    msg = pd.read_csv(args.msg, sep="\t", usecols=["inchikey", "fold"])
    msg_train = set(msg.loc[msg["fold"] == "train", "inchikey"].str[:14])
    meta = pd.read_parquet(config.TRAIN_PARQUET, columns=["ingest_lib", "inchikey14", "normalized_smiles", "adduct",
                                                          "num_peaks"])
    np_rows = meta[(meta["ingest_lib"] == class2eval.REPORT_LIB) & meta["inchikey14"].isin(report_a)
                   & (meta["num_peaks"] > 0)]
    spectra = data.load_rows_by_position(config.TRAIN_PARQUET, np_rows.index, columns=SPEC_COLS)
    spectra = spectra.assign(molecule_id=np_rows["inchikey14"].to_numpy())
    smiles = np_rows.drop_duplicates("inchikey14").set_index("inchikey14")["normalized_smiles"]
    keys = [k for k in report_a if k in smiles.index]
    print(f"report A: {len(report_a)} molecules, {len(keys)} with {class2eval.REPORT_LIB} spectra; "
          f"{len(spectra):,} spectra; unseen by MIST (not in MassSpecGym train): {sum(k not in msg_train for k in keys)}")

    formula, truth = {}, {}
    for k in keys:
        f, packed = mist_view.formula_and_morgan(smiles[k])
        formula[k], truth[k] = f, np.unpackbits(packed).astype(bool)

    model = mist_view.load_encoder(args.mist)
    fp_model, fp_bits = fpnet.load_checkpoint(args.fpnet)
    fp_logits = fpnet.molecule_logits(fp_model, spectra, "single")
    rows = []
    for k in keys:
        mine = spectra[spectra["molecule_id"] == k]
        mh = mine[mine["adduct"] == "[M+H]+"]
        best = mh.loc[[np_rows.loc[mh.index, "num_peaks"].idxmax()]] if len(mh) else mh
        r = {"inchikey14": k, "unseen": k not in msg_train, "n_spectra": len(mine), "n_mh": len(mh),
             "n_true_bits": int(truth[k].sum())}
        for view, part in (("mist_1mh", best), ("mist_all", mine)):
            p = mist_probs(model, part, formula[k]) if len(part) else None
            if p is not None:
                r[f"{view}_t05"] = tanimoto(truth[k], p >= 0.5)
                r[f"{view}_topk"] = tanimoto(truth[k], topk(p, int(truth[k].sum())))
        if fp_logits.get(k) is not None:
            p = fpnet_morgan(fp_logits[k], fp_bits)
            r["fpnet_all_t05"] = tanimoto(truth[k], p >= 0.5)
            r["fpnet_all_topk"] = tanimoto(truth[k], topk(p, int(truth[k].sum())))
        rows.append(r)
    res = pd.DataFrame(rows)
    for t, v in blind_scores(truth, keys, keys).items():
        res[f"blind250_t{t}"] = v
    for t, v in blind_scores(truth, keys, [k for k in keys if k not in msg_train]).items():
        res[f"blind36_t{t}"] = v

    if args.exclude is not None:
        excluded = set(pd.read_csv(args.exclude)["inchi"].str[:14])
        res["clean"] = res["unseen"] & ~res["inchikey14"].isin(excluded - set(msg.loc[msg["fold"] != "train", "inchikey"]))
    if args.out:
        res.to_csv(args.out, index=False)

    cols = [c for c in res.columns if c.startswith(("mist_", "fpnet_", "blind"))]

    def block(label, part) -> dict:
        """Prints the block; returns the deciding comparisons: MIST view minus the better blind (pool, best t)."""
        print(f"\n=== {label}: {len(part)} molecules ({part['mist_1mh_t05'].notna().sum()} with an [M+H]+ MIST "
              f"prediction, {part['mist_all_t05'].notna().sum()} with any)")
        print(part[cols].agg(["mean", "median", "max"]).T.round(3).to_string())
        out = {}
        for view in ("mist_1mh_t05", "mist_all_t05"):
            ok = part.dropna(subset=[view])
            if len(ok) < 2:
                continue
            pool, t = max(((p, t) for p in ("blind250", "blind36") for t in THRESHOLDS),
                          key=lambda pt: ok[f"{pt[0]}_t{pt[1]}"].mean())
            out[view] = {"mist": round(float(ok[view].mean()), 4), "blind": f"{pool} t {t}",
                         **paired(ok[view].to_numpy(), ok[f"{pool}_t{t}"].to_numpy()),
                         "share_ge_0.5": round(float((ok[view] >= 0.5).mean()), 3)}
            print(f"DECIDING {view} - better blind:", out[view])
        return out

    seen = block("SEEN by MIST (pipeline control)", res[~res["unseen"]])
    gate = seen.get("mist_1mh_t05", {})
    if not (gate.get("mean", 0) >= 0.10 and gate.get("ci", (0, 0))[0] > 0):
        print("\nPIPELINE GATE FAILED: MIST does not beat the blind fingerprint by >= 0.10 on molecules it saw; "
              "the unseen block is not shown (sheet: stop).")
        return
    print("\npipeline gate passed")
    block("UNSEEN by MIST (decision)", res[res["unseen"]])
    if "clean" in res:
        block("UNSEEN and not in FRIGID's exclusion list (no NPLIB1; caveat)", res[res["clean"]])


if __name__ == "__main__":
    main()
