"""Premise check for "generated candidates" (Class 3): how often does a simple
analog-derivation generator produce the exact true structure of a molecule
that is absent from our candidate pool?

Design (experiment sheet `docs/research/2026-10-03-generation-experiment-sheet.md`):

* Populations (fixed seed):
    absent      train structures that are in neither COCONUT nor PubChem
                (pool `source == "train"` and not in `pubchem_membership.parquet`),
                excluding those seen only in the synthetic libraries
                (enveda-180 / drug_plus). The closest thing we have to Class 3.
    absent_syn  same, but seen ONLY in enveda-180 / drug_plus (contrast group).
    deleted     COCONUT structures, i.e. a known structure "deleted" from the
                pool. This is the simulation a forum post says overstates reach.
* Analogs: STRUCTURAL nearest neighbours of the truth (Tanimoto on the pool's
  Morgan-2048 fingerprints) within +-200 Da, truth excluded. Two universes:
    pool     any pool structure (most optimistic)
    library  only structures that have a spectrum in train (what a spectral
             analog search can actually return)
    coconut  only COCONUT structures (no same-library siblings: a train-only
             molecule often sits next to other members of the series its
             depositor measured, which a truly novel test molecule may not)
  The real pipeline finds analogs by SPECTRAL similarity without knowing the
  truth, so every universe bounds the reach from above.
* Generator: explicit one-step edits (RDKit reaction SMARTS, own table below),
  applied at every matching site, alone or chained in pairs; only edits whose
  formula change equals truth mass - analog mass (10 ppm) are tried.
* Measures per truth: smallest analog rank that yields the truth (1 step and
  <= 2 steps), number of distinct generated structures not already in the pool
  mass window (decoy burden), best analog Tanimoto.

Never reads spectra. Usage:
    python scripts/generation_premise_check.py --limit 20     # smoke test
    python scripts/generation_premise_check.py                # full run
"""
import argparse
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "data" / "processed" / "generation"
SEED = 20261003
MASS_WINDOW_DA = 200.0
PPM = 10.0
K_MAX = 50
K_REPORT = (6, 10, 50)
UNIVERSES = ("pool", "library", "coconut")
SYNTHETIC_LIBS = {"enveda-180", "drug_plus"}

# Caps that keep the two-step enumeration bounded (per analog).
MAX_FIRST = 40        # products kept per transform application
MAX_INTERMEDIATES = 24
MAX_SECOND = 16
MAX_PER_ANALOG = 300

MASS = {"C": 12.0, "H": 1.00782503207, "O": 15.99491461956, "N": 14.0030740048,
        "S": 31.97207100, "Cl": 34.96885268}

OH = "[OX2H1;!$(OC=O)"          # free hydroxyl that is not a carboxylic acid
HEXOSE = "C1OC(C[OX2H1])C([OX2H1])C([OX2H1])C1[OX2H1]"
DEOXYHEXOSE = "C1OC([CH3])C([OX2H1])C([OX2H1])C1[OX2H1]"
PENTOSE = "C1OCC([OX2H1])C([OX2H1])C1[OX2H1]"
GLUCURONIC = "C1OC(C(=O)[OX2H1])C([OX2H1])C([OX2H1])C1[OX2H1]"
ACYLS = {  # name -> (acyl SMILES attached through its carbonyl carbon, formula change)
    "acetyl": ("C(=O)[CH3]", dict(C=2, H=2, O=1)),
    "malonyl": ("C(=O)CC(=O)[OX2H1]", dict(C=3, H=2, O=3)),
    "benzoyl": ("C(=O)c1ccccc1", dict(C=7, H=4, O=1)),
    "galloyl": ("C(=O)c1cc([OX2H1])c([OX2H1])c([OX2H1])c1", dict(C=7, H=4, O=4)),
    "coumaroyl": ("C(=O)C=Cc1ccc([OX2H1])cc1", dict(C=9, H=6, O=2)),
    "caffeoyl": ("C(=O)C=Cc1ccc([OX2H1])c([OX2H1])c1", dict(C=9, H=6, O=3)),
    "feruloyl": ("C(=O)C=Cc1ccc([OX2H1])c(O[CH3])c1", dict(C=10, H=8, O=3)),
    "tigloyl": ("C(=O)C([CH3])=C[CH3]", dict(C=5, H=6, O=1)),
    "isovaleryl": ("C(=O)[CH2]C([CH3])[CH3]", dict(C=5, H=8, O=1)),
}
SUGARS = {
    "hexose": (HEXOSE, dict(C=6, H=10, O=5)),
    "deoxyhexose": (DEOXYHEXOSE, dict(C=6, H=10, O=4)),
    "pentose": (PENTOSE, dict(C=5, H=8, O=4)),
    "glucuronide": (GLUCURONIC, dict(C=6, H=8, O=6)),
}


def _neg(delta: dict) -> dict:
    return {element: -count for element, count in delta.items()}


def build_transforms() -> dict:
    """name -> (reaction SMARTS, formula change). Small, explicit, one edit each."""
    t = {
        "add_OH_aromatic": ("[cH:1]>>[c:1]O", dict(O=1)),
        "add_OH_aliphatic": ("[CX4;!H0:1]>>[C:1]O", dict(O=1)),
        "del_OH_aromatic": ("[c:1][OX2H1]>>[c:1]", dict(O=-1)),
        "del_OH_aliphatic": ("[CX4:1][OX2H1]>>[C:1]", dict(O=-1)),
        "methylate_O": (OH + ":1]>>[O:1]C", dict(C=1, H=2)),
        "methylate_N": ("[NX3;!H0;!$(NC=O):1]>>[N:1]C", dict(C=1, H=2)),
        "methylate_c": ("[cH:1]>>[c:1]C", dict(C=1, H=2)),
        "methyl_ester": ("[CX3:1](=O)[OX2H1:2]>>[C:1](=O)[O:2]C", dict(C=1, H=2)),
        "demethylate_O": ("[OX2:1][CH3]>>[O:1]", dict(C=-1, H=-2)),
        "demethylate_N": ("[NX3:1][CH3]>>[N:1]", dict(C=-1, H=-2)),
        "demethylate_c": ("[c:1][CH3]>>[c:1]", dict(C=-1, H=-2)),
        "add_methoxy_aromatic": ("[cH:1]>>[c:1]OC", dict(C=1, H=2, O=1)),
        "del_methoxy_aromatic": ("[c:1][OX2][CH3]>>[c:1]", dict(C=-1, H=-2, O=-1)),
        "acetylate_N": ("[NX3;!H0;!$(NC=O):1]>>[N:1]C(C)=O", dict(C=2, H=2, O=1)),
        "deacetylate_N": ("[NX3:1]C(=O)[CH3]>>[N:1]", dict(C=-2, H=-2, O=-1)),
        "saturate_CC": ("[C:1]=[C:2]>>[C:1][C:2]", dict(H=2)),
        "desaturate_CC": ("[CX4;!H0:1][CX4;!H0:2]>>[C:1]=[C:2]", dict(H=-2)),
        "reduce_ketone": ("[CX3;!$(C[O,N]):1]=[OX1:2]>>[C:1][O:2]", dict(H=2)),
        "oxidise_alcohol": ("[CX4;!H0:1][OX2H1:2]>>[C:1]=[O:2]", dict(H=-2)),
        "CH2_to_ketone": ("[CX4H2;!$(C[O,N]):1]>>[C:1]=O", dict(O=1, H=-2)),
        "ketone_to_CH2": ("[CX3;!$(C[O,N]):1]=[OX1]>>[C:1]", dict(O=-1, H=2)),
        "CH3_to_acid": ("[CX4H3:1]>>[C:1](=O)O", dict(O=2, H=-2)),
        "aldehyde_to_acid": ("[CX3H1:1]=[OX1:2]>>[C:1](=[O:2])O", dict(O=1)),
        "decarboxylate": ("[#6:1]C(=O)[OX2H1]>>[#6:1]", dict(C=-1, O=-2)),
        "carboxylate_aromatic": ("[cH:1]>>[c:1]C(=O)O", dict(C=1, O=2)),
        "hydrate_CC": ("[C:1]=[C:2]>>[C:1][C:2]O", dict(H=2, O=1)),
        "dehydrate": ("[CX4;!H0:1][CX4:2][OX2H1]>>[C:1]=[C:2]", dict(H=-2, O=-1)),
        "prenylate_c": ("[cH:1]>>[c:1]CC=C(C)C", dict(C=5, H=8)),
        "prenylate_O": (OH + ":1]>>[O:1]CC=C(C)C", dict(C=5, H=8)),
        "deprenylate": ("[c,O:1][CH2][CH]=C([CH3])[CH3]>>[*:1]", dict(C=-5, H=-8)),
        "sulfate_O": (OH + ":1]>>[O:1]S(=O)(=O)O", dict(S=1, O=3)),
        "desulfate": ("[OX2:1]S(=O)(=O)[OX2H1]>>[O:1]", dict(S=-1, O=-3)),
        "chlorinate_c": ("[cH:1]>>[c:1]Cl", dict(Cl=1, H=-1)),
        "dechlorinate_c": ("[c:1]Cl>>[c:1]", dict(Cl=-1, H=1)),
        "hexose_C_glycoside": ("[cH:1]>>[c:1]C1OC(CO)C(O)C(O)C1O", dict(C=6, H=10, O=5)),
    }
    plain = {"hexose": "C1OC(CO)C(O)C(O)C1O", "deoxyhexose": "C1OC(C)C(O)C(O)C1O",
             "pentose": "C1OCC(O)C(O)C1O", "glucuronide": "C1OC(C(=O)O)C(O)C(O)C1O"}
    for name, (pattern, delta) in SUGARS.items():
        t[f"add_{name}"] = (f"{OH}:1]>>[O:1]{plain[name]}", delta)
        t[f"del_{name}"] = (f"[OX2:1]{pattern}>>[O:1]", _neg(delta))
    plain_acyl = {"acetyl": "C(C)=O", "malonyl": "C(=O)CC(=O)O", "benzoyl": "C(=O)c1ccccc1",
                  "galloyl": "C(=O)c1cc(O)c(O)c(O)c1", "coumaroyl": "C(=O)C=Cc1ccc(O)cc1",
                  "caffeoyl": "C(=O)C=Cc1ccc(O)c(O)c1", "feruloyl": "C(=O)C=Cc1ccc(O)c(OC)c1",
                  "tigloyl": "C(=O)C(C)=CC", "isovaleryl": "C(=O)CC(C)C"}
    for name, (pattern, delta) in ACYLS.items():
        t[f"add_{name}_O"] = (f"{OH}:1]>>[O:1]{plain_acyl[name]}", delta)
        t[f"del_{name}_O"] = (f"[OX2:1]{pattern}>>[O:1]", _neg(delta))
    return t


TRANSFORMS = build_transforms()
NAMES = list(TRANSFORMS)
DELTA = np.array([sum(MASS[e] * n for e, n in TRANSFORMS[name][1].items()) for name in NAMES])
_PAIR_I, _PAIR_J = np.triu_indices(len(NAMES))
PAIR_DELTA = DELTA[_PAIR_I] + DELTA[_PAIR_J]
_RXN = {}


def wilson(hits: int, n: int) -> tuple:
    """95 % Wilson interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    z = 1.959964
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def _reaction(name: str):
    if name not in _RXN:
        from rdkit.Chem import AllChem
        _RXN[name] = AllChem.ReactionFromSmarts(TRANSFORMS[name][0])
    return _RXN[name]


def apply(mol, name: str, cap: int) -> list:
    """Distinct sanitised single-fragment products of one transform on `mol`."""
    from rdkit import Chem
    out, seen = [], set()
    try:
        products = _reaction(name).RunReactants((mol,), maxProducts=4 * cap)
    except Exception:
        return out
    for (product,) in products:
        try:
            Chem.SanitizeMol(product)
            smiles = Chem.MolToSmiles(product, isomericSmiles=False)
        except Exception:
            continue
        if "." in smiles or smiles in seen:
            continue
        seen.add(smiles)
        out.append((smiles, product))
        if len(out) >= cap:
            break
    return out


def derive(smiles: str, delta: float, tol: float) -> dict:
    """Products of `smiles` whose formula change has mass `delta` (+-tol):
    {non-isomeric SMILES: (number of steps, transform names)}; one-step products first."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    parent = Chem.MolToSmiles(mol, isomericSmiles=False)
    out = {}
    for i in np.flatnonzero(np.abs(DELTA - delta) <= tol):
        for product_smiles, _ in apply(mol, NAMES[i], MAX_FIRST):
            if product_smiles != parent:
                out.setdefault(product_smiles, (1, NAMES[i]))
    first_cache = {}
    for p in np.flatnonzero(np.abs(PAIR_DELTA - delta) <= tol):
        i, j = int(_PAIR_I[p]), int(_PAIR_J[p])
        for a, b in ((i, j), (j, i)) if i != j else ((i, j),):
            if a not in first_cache:
                first_cache[a] = apply(mol, NAMES[a], MAX_FIRST)[:MAX_INTERMEDIATES]
            for _, intermediate in first_cache[a]:
                for product_smiles, _ in apply(intermediate, NAMES[b], MAX_SECOND):
                    if product_smiles != parent:
                        out.setdefault(product_smiles, (2, NAMES[a] + " + " + NAMES[b]))
                if len(out) >= MAX_PER_ANALOG:
                    return out
    return out


def self_test() -> None:
    """Every transform must fire on a probe and change the mass by its declared amount."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    probes = [
        "COc1cc(C=CC(=O)OC2C(O)C(CO)OC(Oc3cc(O)c4c(c3)OC(c3ccc(O)c(O)c3)CC4=O)C2O)ccc1O",
        "CC(=O)OC1CCC2(C)C(CCC3C2CC(O)C2(C)C(C(C)CCC(=O)O)CCC32)C1",
        "CN(C)CCc1c[nH]c2ccc(OS(=O)(=O)O)cc12", "CC(=O)NC(Cc1ccc(Cl)cc1C)C(=O)OC", "CC(C)=CCc1c(O)cc(O)cc1OCC=C(C)C",
        "CC1OC(Oc2ccccc2C=O)C(O)C(O)C1O", "OC1COC(Oc2ccccc2)C(O)C1O", "O=C(O)C1OC(Oc2ccccc2)C(O)C(O)C1O",
        "O=C(O)CC(=O)OCc1ccccc1", "O=C(OCC1CCCCC1)c1ccccc1", "O=C(OC1CCCCC1)c1cc(O)c(O)c(O)c1",
        "O=C(C=Cc1ccc(O)cc1)OC1CCCCC1", "O=C(C=Cc1ccc(O)c(O)c1)OC1CCCCC1", "CC=C(C)C(=O)OC1CCCCC1",
        "CC(C)CC(=O)OC1CCCCC1", "NCCc1ccccc1", "OCC1OC(Oc2ccccc2)C(O)C(O)C1O",
    ]
    mols = [Chem.MolFromSmiles(s) for s in probes]
    for index, name in enumerate(NAMES):
        ok = False
        for mol in mols:
            base = Descriptors.ExactMolWt(mol)
            for _, product in apply(mol, name, 8):
                ok = ok or abs(Descriptors.ExactMolWt(product) - base - DELTA[index]) < 1e-4
        assert ok, f"transform {name} never produced its declared mass change on the probes"


def work(task: dict) -> dict:
    """Generate from every analog of one truth; report the smallest analog rank
    that yields the truth and the number of distinct new structures."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog("rdApp.*")
    started = time.time()
    truth_key, truth_mass = task["key"], task["mass"]
    tol = truth_mass * PPM / 1e6
    window_keys = set(task["window_keys"])
    derived, key_of = {}, {}
    row = {"key": truth_key, "population": task["population"], "seconds": 0.0}
    for universe in UNIVERSES:
        best = {1: 0, 2: 0}                 # smallest 1-based analog rank yielding the truth
        hit_tanimoto = {1: np.nan, 2: np.nan}
        hit_transform = ""
        any_rank, one_rank = {}, {}         # new generated key -> analog rank of first appearance
        for rank, (smiles, analog_mass, similarity) in enumerate(task[universe], start=1):
            if smiles not in derived:
                derived[smiles] = derive(smiles, truth_mass - analog_mass, tol)
            for product, (steps, transform) in derived[smiles].items():
                if product not in key_of:
                    mol = Chem.MolFromSmiles(product)
                    good = mol is not None and abs(Descriptors.ExactMolWt(mol) - truth_mass) <= tol
                    key_of[product] = Chem.MolToInchiKey(mol)[:14] if good else None
                key = key_of[product]
                if key is None:
                    continue
                if key == truth_key:
                    if best[2] == 0:
                        hit_transform = transform
                    for level in (1, 2):
                        if steps <= level and best[level] == 0:
                            best[level] = rank
                            hit_tanimoto[level] = similarity
                elif key not in window_keys:
                    any_rank.setdefault(key, rank)
                    if steps == 1:
                        one_rank.setdefault(key, rank)
        ranks_1 = np.fromiter(one_rank.values(), dtype=int, count=len(one_rank))
        ranks_2 = np.fromiter(any_rank.values(), dtype=int, count=len(any_rank))
        row[f"{universe}_hit_rank_1step"] = best[1]
        row[f"{universe}_hit_rank_2step"] = best[2]
        row[f"{universe}_hit_tanimoto_2step"] = hit_tanimoto[2]
        row[f"{universe}_hit_transform"] = hit_transform
        for k in K_REPORT:
            row[f"{universe}_n_new_1step_k{k}"] = int((ranks_1 <= k).sum())
            row[f"{universe}_n_new_2step_k{k}"] = int((ranks_2 <= k).sum())
        row[f"{universe}_best_tanimoto"] = task[universe][0][2] if task[universe] else np.nan
        row[f"{universe}_n_analogs"] = len(task[universe])
    row["seconds"] = time.time() - started
    return row


def top_analogs(pool, words, bit_count, row: int, masks: dict) -> dict:
    """Top-K_MAX structural neighbours of pool row `row` within the mass window,
    per analog universe: {universe: [(smiles, mass, tanimoto)]}, most similar first.
    `words` is the packed fingerprint matrix viewed as uint64 (fast popcount)."""
    mass = pool.neutral_mass[row]
    lo = np.searchsorted(pool.neutral_mass, mass - MASS_WINDOW_DA, side="left")
    hi = np.searchsorted(pool.neutral_mass, mass + MASS_WINDOW_DA, side="right")
    inter = np.bitwise_count(words[lo:hi] & words[row]).sum(axis=1, dtype=np.int32)
    union = bit_count[lo:hi] + int(bit_count[row]) - inter
    similarity = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    similarity[row - lo] = -1.0                      # never the truth itself
    out = {}
    for universe, allowed in masks.items():
        idx = np.flatnonzero(allowed[lo:hi] & (similarity >= 0))
        top = idx[np.argsort(-similarity[idx], kind="stable")[:K_MAX]]
        out[universe] = [(pool.smiles[lo + t], float(pool.neutral_mass[lo + t]), float(similarity[t])) for t in top]
    return out


def np_likeness(smiles_list) -> np.ndarray:
    """RDKit Contrib natural-product-likeness score (Ertl); > 0 leans natural product."""
    import os
    from rdkit import Chem, RDConfig
    sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
    import npscorer
    model = npscorer.readNPModel()
    return np.array([npscorer.scoreMol(Chem.MolFromSmiles(s), model) for s in smiles_list])


def sample_populations(pool, limit):
    """Sampled pool rows per population, and one mask of allowed analog rows per
    universe (pool = any; library = has a spectrum in train; coconut = COCONUT)."""
    from src import config, data
    in_pubchem = set(pd.read_parquet(config.DATA_PROCESSED_DIR / "pubchem_membership.parquet")["inchikey14"])
    meta = data.load_metadata(config.TRAIN_PARQUET, columns=["inchikey14", "ingest_lib"]).drop_duplicates()
    meta["synthetic"] = meta["ingest_lib"].isin(SYNTHETIC_LIBS)
    only_synthetic = meta.groupby("inchikey14")["synthetic"].all()
    library_keys = set(meta["inchikey14"])
    frame = pd.read_parquet(config.DATA_PROCESSED_DIR / "pool" / "pool.parquet",
                            columns=["inchikey14", "source", "charged", "multi_fragment"])
    usable = (~frame["charged"] & ~frame["multi_fragment"]).to_numpy()
    usable = usable & (pool.neutral_mass >= 150) & (pool.neutral_mass <= 1200)
    absent = usable & (frame["source"] == "train").to_numpy() & ~frame["inchikey14"].isin(in_pubchem).to_numpy()
    synthetic = frame["inchikey14"].map(only_synthetic).fillna(False).astype(bool).to_numpy()
    groups = {
        "absent": (np.flatnonzero(absent & ~synthetic), limit or 500),
        "absent_syn": (np.flatnonzero(absent & synthetic), limit or 200),
        "deleted": (np.flatnonzero(usable & (frame["source"] == "coconut").to_numpy()), limit or 300),
    }
    rng = np.random.default_rng(SEED)
    parts = []
    for name, (rows, n) in groups.items():
        chosen = np.sort(rng.choice(rows, size=min(n, len(rows)), replace=False))
        parts.append(pd.DataFrame({"row": chosen, "population": name, "eligible": len(rows)}))
    libraries = meta.groupby("inchikey14")["ingest_lib"].agg(lambda libs: "|".join(sorted(libs)))
    sample = pd.concat(parts, ignore_index=True)
    sample["libraries"] = pd.Series(pool.inchikey14[sample["row"].to_numpy()]).map(libraries).fillna("").to_numpy()
    masks = {"pool": np.ones(len(frame), dtype=bool),
             "library": frame["inchikey14"].isin(library_keys).to_numpy(),
             "coconut": (frame["source"] == "coconut").to_numpy()}
    return sample, masks


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    strata = {"all": lambda f, u: np.ones(len(f), bool),
              "best analog Tanimoto >= 0.7": lambda f, u: f[f"{u}_best_tanimoto"].to_numpy() >= 0.7,
              "best analog Tanimoto < 0.7": lambda f, u: f[f"{u}_best_tanimoto"].to_numpy() < 0.7,
              "NP-likeness > 0": lambda f, u: f["np_score"].to_numpy() > 0,
              "NP-likeness <= 0": lambda f, u: f["np_score"].to_numpy() <= 0}
    for population, frame in rows.groupby("population", sort=False):
        for universe in UNIVERSES:
            for stratum, mask_of in strata.items():
                part = frame[mask_of(frame, universe)]
                for steps in (1, 2):
                    for k in K_REPORT:
                        rank = part[f"{universe}_hit_rank_{steps}step"].to_numpy()
                        hits = int(((rank > 0) & (rank <= k)).sum())
                        low, high = wilson(hits, len(part))
                        new = part[f"{universe}_n_new_{steps}step_k{k}"]
                        some = len(part) > 0
                        out.append({"population": population, "analogs": universe, "stratum": stratum,
                                    "max_steps": steps, "k": k, "n": len(part), "hits": hits,
                                    "reach": hits / len(part) if some else np.nan,
                                    "ci95_low": low, "ci95_high": high,
                                    "new_candidates_median": float(new.median()) if some else np.nan,
                                    "new_candidates_mean": float(new.mean()) if some else np.nan,
                                    "new_candidates_p90": float(new.quantile(0.9)) if some else np.nan,
                                    "share_with_any_candidate": float((new > 0).mean()) if some else np.nan})
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Premise check for generated (Class 3) candidates.")
    parser.add_argument("--limit", type=int, default=0, help="molecules per population (smoke test)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    from src.pool import load_pool
    started = time.time()
    self_test()
    print(f"{len(NAMES)} transforms, self-test ok", flush=True)
    pool = load_pool()
    words = np.ascontiguousarray(pool.fingerprints).view(np.uint64)
    bit_count = np.bitwise_count(words).sum(axis=1, dtype=np.int32)
    sample, masks = sample_populations(pool, args.limit)
    print(sample.groupby("population", sort=False)["eligible"].agg(["first", "size"]), flush=True)

    tasks = []
    for row, population in zip(sample["row"], sample["population"]):
        mass = pool.neutral_mass[row]
        tol = mass * PPM / 1e6
        lo = np.searchsorted(pool.neutral_mass, mass - tol, side="left")
        hi = np.searchsorted(pool.neutral_mass, mass + tol, side="right")
        task = {"key": pool.inchikey14[row], "mass": float(mass), "population": population,
                "smiles": pool.smiles[row],
                "window_keys": [k for k in pool.inchikey14[lo:hi] if k != pool.inchikey14[row]]}
        task.update(top_analogs(pool, words, bit_count, row, masks))
        tasks.append(task)
    print(f"analogs ready for {len(tasks)} molecules ({time.time() - started:.0f}s)", flush=True)
    truth_smiles = [t.pop("smiles") for t in tasks]
    del pool, words

    results = []
    with Pool(args.workers) as workers:
        for done, row in enumerate(workers.imap(work, tasks, chunksize=2), start=1):
            results.append(row)
            if done % 100 == 0:
                print(f"  {done}/{len(tasks)} ({time.time() - started:.0f}s)", flush=True)
    rows = pd.DataFrame(results)
    rows["smiles"] = truth_smiles
    rows["libraries"] = sample["libraries"].to_numpy()
    rows["mass"] = [t["mass"] for t in tasks]
    rows["window_size"] = [len(t["window_keys"]) for t in tasks]
    rows["np_score"] = np_likeness(truth_smiles)

    summary = summarise(rows)
    suffix = f"_limit{args.limit}" if args.limit else ""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(OUT_DIR / f"premise_check_rows{suffix}.parquet")
    summary.to_csv(OUT_DIR / f"premise_check_summary{suffix}.csv", index=False)
    (OUT_DIR / f"premise_check_config{suffix}.json").write_text(json.dumps({
        "seed": SEED, "mass_window_da": MASS_WINDOW_DA, "ppm": PPM, "k_max": K_MAX, "n_transforms": len(NAMES),
        "caps": {"first": MAX_FIRST, "intermediates": MAX_INTERMEDIATES, "second": MAX_SECOND,
                 "per_analog": MAX_PER_ANALOG},
        "seconds": round(time.time() - started), "max_seconds_per_molecule": float(rows["seconds"].max())}, indent=2))
    pd.set_option("display.width", 250)
    shown = summary[summary["stratum"] == "all"].drop(columns=["stratum"])
    print(shown.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"total {time.time() - started:.0f}s; slowest molecule {rows['seconds'].max():.0f}s")


if __name__ == "__main__":
    main()
