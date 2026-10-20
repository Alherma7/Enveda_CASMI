"""Labels by the metric's identity (audit 2026-10-20, docs/research/2026-10-20-metric-labels-sheet.md).

The ranker tables label a candidate correct when its plain InChIKey14 is the answer's. The official metric matches on
the stereo-free, tautomer-canonical InChIKey14 (`evaluate.canonicalize_to_inchikey14`), so a pool structure that is a
tautomer of the answer ("twin") counts as a hit on the leaderboard and as a miss in our tables. Twins share the
molecular formula, so only candidates at the answer's neutral mass are canonicalized."""
import pandas as pd

MASS_TOL_DA = 1e-4


def twin_pairs(pairs: pd.DataFrame, smiles: pd.Series, mass: pd.Series, key_fn) -> pd.DataFrame:
    """(molecule, candidate) rows of `pairs` whose candidate is a different pool structure with the molecule's
    metric key. `smiles` / `mass`: pool SMILES and neutral mass by plain InChIKey14."""
    pairs = pairs[["molecule", "candidate"]].drop_duplicates()
    pairs = pairs[pairs["molecule"] != pairs["candidate"]]
    same_mass = (pairs["candidate"].map(mass) - pairs["molecule"].map(mass)).abs() < MASS_TOL_DA
    pairs = pairs[same_mass.to_numpy()]
    keys = {}

    def key(inchikey14):
        if inchikey14 not in keys:
            keys[inchikey14] = key_fn(smiles.get(inchikey14))
        return keys[inchikey14]

    hit = [key(m) is not None and key(m) == key(c) for m, c in pairs.itertuples(index=False)]
    return pairs[hit].reset_index(drop=True)


def relabel(frame: pd.DataFrame, twins: pd.DataFrame) -> pd.DataFrame:
    """Copy of `frame` with label 1 on the rows of `twins` (molecule, candidate)."""
    out = frame.copy()
    index = pd.MultiIndex.from_frame(twins[["molecule", "candidate"]])
    rows = pd.MultiIndex.from_arrays([out["molecule"], out["candidate"]]).isin(index)
    out.loc[rows, "label"] = 1
    return out
