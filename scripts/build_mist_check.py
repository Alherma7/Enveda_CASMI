"""MIST self-check file (plan Task 7 Step 1): 20 synthetic [M+H]+ spectra (whole molecule, -H2O, -CO) and the
real checkpoint's predictions for them, so the Kaggle kernel can prove it loads and runs MIST identically.
python scripts/build_mist_check.py  ->  models/mist/mist_check.npz"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import mist_view  # noqa: E402

MASS = {"C": 12.0, "H": 1.00782503207, "N": 14.0030740048, "O": 15.99491461956, "P": 30.97376163}
PROTON = MASS["H"] - 0.00054858
FORMULAS = [  # (C, H, N, O, P)
    (6, 12, 0, 6, 0), (9, 10, 0, 4, 0), (15, 10, 0, 5, 0), (10, 16, 5, 13, 3), (8, 10, 4, 2, 0),
    (15, 10, 0, 7, 0), (21, 20, 0, 12, 0), (9, 11, 1, 2, 0), (10, 13, 5, 4, 0), (16, 18, 0, 9, 0),
    (20, 24, 2, 2, 0), (27, 30, 0, 16, 0), (17, 19, 1, 3, 0), (12, 22, 0, 11, 0), (7, 6, 0, 3, 0),
    (18, 32, 0, 2, 0), (11, 12, 2, 2, 0), (30, 48, 0, 3, 0), (19, 22, 0, 6, 0), (13, 18, 0, 3, 0)]


def text(c, h, n, o, p):
    return "".join(f"{el}{k if k > 1 else ''}" for el, k in zip("CHNOP", (c, h, n, o, p)) if k)


def mass(c, h, n, o, p):
    return c * MASS["C"] + h * MASS["H"] + n * MASS["N"] + o * MASS["O"] + p * MASS["P"]


if __name__ == "__main__":
    model = mist_view.load_encoder(ROOT / "models/mist/mist_msg.pt")
    formulas, mzs, precursors, expected = [], [], [], []
    for c, h, n, o, p in FORMULAS:
        precursor = mass(c, h, n, o, p) + PROTON
        mz = np.array([precursor, mass(c, h - 2, n, o - 1, p) + PROTON, mass(c - 1, h, n, o - 1, p) + PROTON])
        rows = pd.DataFrame({"ms2_mzs": [mz], "ms2_normalized_intensities": [np.array([0.5, 1.0, 0.7])],
                             "precursor_mz": [precursor], "adduct": ["[M+H]+"]})
        formula = text(c, h, n, o, p)
        pred = mist_view.molecule_predictions(model, rows, {formula})
        assert formula in pred, formula
        formulas.append(formula), mzs.append(mz), precursors.append(precursor), expected.append(pred[formula])
    np.savez(ROOT / "models/mist/mist_check.npz", formulas=np.array(formulas), mz=np.stack(mzs),
             intensity=np.array([0.5, 1.0, 0.7]), precursor=np.array(precursors), expected=np.stack(expected))
    print(f"{len(formulas)} spectra; expected {np.stack(expected).shape}, mean prob {np.mean(expected):.4f}")
