"""Can our FPNet replace MIST as FRIGID's encoder? (follow-up of docs/research/2026-10-16-frigid-premise-sheet.md)

FRIGID's decoder reads a 4096-bit radius-2 Morgan fingerprint; FPNet's target starts with exactly that block
(src/fingerprints.py). On enveda-180 timsTOF molecules unseen by MIST, MIST's prediction reached Tanimoto 0.25
(= a fixed spectrum-blind fingerprint). Here: the same selection (enveda-180, [M+H]+, no spectra in other train
libraries) restricted to structures FPNet's held-out checkpoints never trained on (every cohort but `train`);
100 molecules, seed 0. Rule fixed before measuring: mean Tanimoto >= 0.5 -> write the FRIGID-with-FPNet sheet;
0.4-0.5 grey; < 0.4 -> this route does not help.

    python scripts/fpnet_frigid_encoder_check.py --cohorts <cohorts.json> --single <s_ctr_aug_best.pt> \
        --merged <m_ctr_aug_best.pt> [--n 100] [--out <csv>]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config, data, fpnet, mist_view  # noqa: E402

LIB = "enveda-180"
MORGAN_BITS = 4096
SPEC_COLS = ["ms2_mzs", "ms2_normalized_intensities", "precursor_mz", "adduct", "instrument_type",
             "ionization_mode", "collision_energy_ev"]


def tanimoto(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def morgan_prob(logits: np.ndarray, bits: np.ndarray) -> np.ndarray:
    """Probabilities on the 4096 Morgan-r2 bits; bits the model does not predict (never or always set in
    training) are 0."""
    p = np.zeros(MORGAN_BITS, dtype=np.float32)
    keep = bits < MORGAN_BITS
    p[bits[keep]] = 1.0 / (1.0 + np.exp(-logits[keep]))
    return p


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohorts", type=Path, required=True)
    parser.add_argument("--single", type=Path, required=True, help="held-out single-view checkpoint (s_ctr_aug)")
    parser.add_argument("--merged", type=Path, required=True, help="held-out merged-view checkpoint (m_ctr_aug)")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    cohorts = json.loads(args.cohorts.read_text())
    unseen = set().union(*(set(v) for k, v in cohorts.items() if k != "train"))
    meta = pd.read_parquet(config.TRAIN_PARQUET, columns=["ingest_lib", "inchikey14", "normalized_smiles",
                                                          "adduct", "ionization_mode", "num_peaks"])
    other_libs = set(meta.loc[meta["ingest_lib"] != LIB, "inchikey14"])
    e180 = meta[meta["ingest_lib"] == LIB]
    mh = e180[(e180["adduct"] == "[M+H]+") & (e180["ionization_mode"] == "positive")]
    keys = sorted((set(mh["inchikey14"]) - other_libs) & unseen)
    print(f"enveda-180 [M+H]+ only-enveda structures unseen by FPNet: {len(keys):,}")
    rng = np.random.default_rng(args.seed)
    keys = [keys[i] for i in rng.permutation(len(keys))[:args.n]]
    cohort_of = {k: n for n, v in cohorts.items() if n != "train" for k in set(v) & set(keys)}

    best = mh[mh["inchikey14"].isin(keys)].sort_values("num_peaks", ascending=False).drop_duplicates("inchikey14")
    all_e180 = e180[e180["inchikey14"].isin(keys) & (e180["num_peaks"] > 0)]
    spectra = data.load_rows_by_position(config.TRAIN_PARQUET, all_e180.index, columns=SPEC_COLS)
    spectra = spectra.assign(molecule_id=all_e180["inchikey14"].to_numpy())
    one = spectra.loc[best.index].assign(molecule_id=best["inchikey14"].to_numpy())

    s_model, s_bits = fpnet.load_checkpoint(args.single)
    m_model, m_bits = fpnet.load_checkpoint(args.merged)
    views = {"single_1spec": fpnet.molecule_logits(s_model, one, "single"),
             "single_allspec": fpnet.molecule_logits(s_model, spectra, "single"),
             "merged_allspec": fpnet.molecule_logits(m_model, spectra, "merged")}
    bits_of = {"single_1spec": s_bits, "single_allspec": s_bits, "merged_allspec": m_bits}

    smiles = best.set_index("inchikey14")["normalized_smiles"]
    truth = {k: np.unpackbits(mist_view.formula_and_morgan(smiles[k])[1]).astype(bool) for k in keys}
    # spectrum-blind reference: one fixed fingerprint (bits set in >= t of the OTHER cohort molecules, best t)
    mat = np.stack([truth[k] for k in keys])
    blind = {}
    for t in (0.1, 0.2, 0.3, 0.4, 0.5):
        blind[t] = np.mean([tanimoto(truth[k], (mat.sum(0) - mat[i]) / (len(keys) - 1) >= t)
                            for i, k in enumerate(keys)])
    rows = []
    for k in keys:
        r = {"inchikey14": k, "cohort": cohort_of.get(k), "n_spectra": int((all_e180["inchikey14"] == k).sum()),
             "n_true_bits": int(truth[k].sum())}
        for view, z in views.items():
            if z.get(k) is None:
                continue
            p = morgan_prob(z[k], bits_of[view])
            r[f"{view}_t05"] = tanimoto(truth[k], p >= 0.5)
            r[f"{view}_t03"] = tanimoto(truth[k], p >= 0.3)
            r[f"{view}_topk"] = tanimoto(truth[k], np.isin(np.arange(MORGAN_BITS), np.argsort(-p)[:truth[k].sum()]))
        rows.append(r)
    res = pd.DataFrame(rows)
    print(f"molecules: {len(res)}; cohorts: {res['cohort'].value_counts().to_dict()}; "
          f"spectra/molecule median {res['n_spectra'].median():.0f}")
    print("spectrum-blind fixed fingerprint, mean Tanimoto by threshold:",
          {t: round(v, 3) for t, v in blind.items()})
    cols = [c for c in res.columns if c.endswith(("_t05", "_t03", "_topk"))]
    print(res[cols].describe().loc[["mean", "50%", "max"]].round(3).T.to_string())
    print("by cohort (single_1spec_t05):", res.groupby("cohort")["single_1spec_t05"].mean().round(3).to_dict())
    print("share >= 0.5 (single_1spec_t05):", round(float((res["single_1spec_t05"] >= 0.5).mean()), 3))
    if args.out:
        res.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
