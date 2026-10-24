"""MIST as a second spectrum -> fingerprint view (spec 2026-09-28-mist-view-design.md). The encoder
code is FRIGID's (src/mist_model.py, Apache 2.0, see NOTICE_MIST); the checkpoint mist_msg.pt is
CC BY-NC 4.0 and never committed (models/mist/)."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

from src import mist_model

# FRIGID configs/spec2mol_benchmark_msg.yaml, "mist_encoder" block (MSG = MassSpecGym large model)
MSG_ENCODER_CONFIG = {
    "form_embedder": "pos-cos", "output_size": 4096, "hidden_size": 640, "spectra_dropout": 0.1,
    "peak_attn_layers": 2, "num_heads": 8, "set_pooling": "cls", "refine_layers": 4,
    "pairwise_featurization": True, "embed_instrument": False, "inten_transform": "float",
    "magma_modulo": 2048, "inten_prob": 0.1, "remove_prob": 0.5, "cls_type": "ms1",
    "spec_features": "peakformula", "mol_features": "fingerprint", "top_layers": 1,
}


def build_encoder(config: dict | None = None) -> torch.nn.Module:
    return mist_model.SpectraEncoderGrowing(**(config or MSG_ENCODER_CONFIG))


def _encoder_state(state: dict) -> dict:
    """FRIGID Spec2MolModel._load_encoder_weights: keep encoder keys, strip `encoder.`, map
    `spectra_i.` to `spectra_encoder.i.`."""
    out = {}
    for key, value in state.items():
        if key.startswith("encoder."):
            key = key[len("encoder."):]
        elif key.startswith(("backbone.", "conditioner.", "formula_conditioner.", "fingerprint_conditioner.")):
            continue
        for i in range(3):
            if key.startswith(f"spectra_{i}."):
                key = key.replace(f"spectra_{i}.", f"spectra_encoder.{i}.", 1)
        out[key] = value
    return out


def load_encoder(path, device: str = "cpu") -> torch.nn.Module:
    # weights_only=False: FRIGID saves plain pickled dicts (as its own loaders do); the file is the
    # Zenodo record 19685145 archive's member, extracted by hand (plan Task 1 Step 1)
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    config = dict(MSG_ENCODER_CONFIG)
    if isinstance(checkpoint, dict) and "encoder_state_dict" in checkpoint:
        config.update({k: v for k, v in checkpoint.get("encoder_config", {}).items() if k in config})
        state = checkpoint["encoder_state_dict"]
    else:
        state = _encoder_state(checkpoint.get("state_dict", checkpoint))
    model = build_encoder(config)
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def load_scaled_encoder(path, device: str = "cpu") -> torch.nn.Module:
    """A coleygroup/MIST EMA checkpoint (Zenodo 23303289, MIT): FRIGID 5adba44
    src/mist/models/checkpoint.load_mist_checkpoint; model code vendored in src/mist_scaled."""
    from src.mist_scaled import ScaledMIST

    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or not {"ema_model", "config"} <= checkpoint.keys():
        raise ValueError("Expected a coleygroup/MIST checkpoint with config and ema_model")
    model = ScaledMIST(**checkpoint["config"]["model"])
    model.load_state_dict(checkpoint["ema_model"], strict=True)
    return model.eval().to(device)


# our adduct names -> MIST's ION_LST names; every other adduct (all negative ones) is not usable
MIST_ION = {"[M+H]+": "[M+H]+", "[M+NH4]+": "[M+H3N+H]+", "[M-H2O+H]+": "[M-H2O+H]+",
            "[M-2H2O+H]+": "[M-H4O2+H]+", "[M+Na]+": "[M+Na]+", "[M+K]+": "[M+K]+"}
# MIST's assign_subformulae defaults (samgoldman97/mist main_v2); plan Task 3 checks them on MSG's own JSON
MASS_DIFF_PPM, INTEN_THRESH, MAX_PEAKS = 20.0, 0.001, 60  # 60 = MassSpecGym preprocessing (Task 3)
PEAK_TYPE_FRAG, PEAK_TYPE_CLS = 0, 3  # PeakFormula.cat_types


def annotate(mz, intensity, precursor_mz: float, adduct: str, formula: str) -> dict | None:
    """One spectrum -> MIST's subformula tree for root `formula`, exactly as MIST's offline
    assign_subformulae would write it (process_spec_file, then assign_subforms)."""
    ion = MIST_ION.get(adduct)
    if ion is None or not formula or not mist_model.has_valid_els(formula):
        return None
    mz, intensity = np.asarray(mz, dtype=np.float64), np.asarray(intensity, dtype=np.float64)
    if len(mz) == 0 or not (mz <= precursor_mz + 1).any():  # process_spec_file would divide by an empty max
        return None
    spec = mist_model.process_spec_file({"parentmass": precursor_mz}, [("spec", np.column_stack([mz, intensity]))],
                                        max_inten=INTEN_THRESH, max_peaks=MAX_PEAKS)
    if spec is None or len(spec) == 0:
        return None
    tree = mist_model.assign_subforms(formula, spec, ion, mass_diff_thresh=MASS_DIFF_PPM)
    return None if tree["output_tbl"] is None else tree


def featurize(tree: dict, max_peaks: int | None = None) -> dict:
    """FRIGID PeakFormula._featurize at inference (no augmentation, cls "ms1", float intensities).
    `max_peaks` keeps the most intense fragments, most intense first (FRIGID 5adba44 `max_peaks: 10`,
    the off-by-one fixed); None keeps them all in table order (d242a2c, `max_peaks: null`)."""
    table = tree["output_tbl"]
    order = np.arange(len(table["formula"]))
    if max_peaks is not None:
        order = np.argsort(list(table["ms2_inten"]))[::-1][:max_peaks]
    frags, intens, ions = ([list(table[k])[i] for i in order] for k in ("formula", "ms2_inten", "ions"))
    forms = [mist_model.formula_to_dense(f) for f in frags] + [mist_model.formula_to_dense(tree["cand_form"])]
    return {
        "form_vec": np.array(forms),
        "frag_intens": np.array(intens + [1.0]),
        "ion_vec": [mist_model.get_ion_idx(i) for i in ions] + [mist_model.get_ion_idx(tree["cand_ion"])],
        "peak_type": np.array([PEAK_TYPE_FRAG] * len(frags) + [PEAK_TYPE_CLS]),
        "instrument": 0,  # embed_instrument is False for the MSG encoder
    }


def collate(items: list[dict]) -> dict:
    """FRIGID PeakFormula.collate_fn."""
    lengths = np.array([len(item["peak_type"]) for item in items])
    pad = lengths.max() - lengths
    pad1 = lambda values, p: torch.nn.functional.pad(values, (0, int(p)))  # noqa: E731
    return {
        "types": torch.stack([pad1(torch.from_numpy(i["peak_type"]), p) for i, p in zip(items, pad)]).long(),
        "form_vec": torch.stack([torch.nn.functional.pad(torch.from_numpy(i["form_vec"]), (0, 0, 0, int(p)))
                                 for i, p in zip(items, pad)]).float(),
        "ion_vec": torch.stack([pad1(torch.FloatTensor(i["ion_vec"]), p) for i, p in zip(items, pad)]).float(),
        "intens": torch.stack([pad1(torch.from_numpy(i["frag_intens"]), p) for i, p in zip(items, pad)]).float(),
        "names": ["spec"] * len(items),
        "num_peaks": torch.from_numpy(lengths).long(),
        "instruments": torch.FloatTensor([i["instrument"] for i in items]),
    }


MORGAN_FILE, FORMULA_FILE = "fp_morgan4096.npy", "mist_formula.npy"
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=4096)


def formula_and_morgan(smiles: str) -> tuple[str, np.ndarray]:
    """Neutral formula and packed 4096-bit radius-2 Morgan fingerprint (FRIGID FingerprintFeaturizer)."""
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        return "", np.zeros(512, dtype=np.uint8)
    return CalcMolFormula(mol), np.packbits(_MORGAN.GetFingerprintAsNumPy(mol).astype(np.uint8))


def molecule_predictions(model, rows: pd.DataFrame, formulas) -> dict:
    """Mean MIST probabilities over the molecule's usable spectra, per candidate formula."""
    out = {}
    for formula in sorted(set(formulas) - {""}):
        items = []
        for mz, it, pmz, adduct in zip(rows["ms2_mzs"], rows["ms2_normalized_intensities"],
                                       rows["precursor_mz"], rows["adduct"]):
            tree = annotate(mz, it, float(pmz), adduct, formula)
            if tree is not None:
                items.append(featurize(tree))
        if items:
            with torch.no_grad():
                probs, _aux = model(collate(items))
            out[formula] = probs.mean(dim=0).cpu().numpy().astype(np.float64)
    return out


def candidate_scores(pred_by_formula: dict, cand_formulas: np.ndarray, cand_packed: np.ndarray) -> np.ndarray:
    """cosine(prediction for the candidate's own formula, its Morgan-4096 bits); NaN when that formula
    has no prediction or the fingerprint is empty."""
    out = np.full(len(cand_formulas), np.nan)
    bits = np.unpackbits(np.asarray(cand_packed, dtype=np.uint8), axis=1)[:, :4096].astype(np.float64)
    norms = np.linalg.norm(bits, axis=1)
    for formula, pred in pred_by_formula.items():
        rows = np.flatnonzero(cand_formulas == formula)
        ok = rows[norms[rows] > 0]
        if len(ok):
            out[ok] = bits[ok] @ pred / (norms[ok] * np.linalg.norm(pred) + 1e-12)
    return out


@dataclass
class MistScorer:
    """Per-molecule MIST scores for Channel 2 candidates (pool row indices)."""

    model: object
    formulas: np.ndarray
    morgan: np.ndarray

    @classmethod
    def load(cls, checkpoint, pool_dir, n_pool: int, device: str = "cpu") -> "MistScorer":
        formulas = np.load(Path(pool_dir) / FORMULA_FILE)
        morgan = np.load(Path(pool_dir) / MORGAN_FILE, mmap_mode="r")
        if len(formulas) != n_pool or len(morgan) != n_pool:
            raise ValueError(f"MIST assets have {len(formulas)}/{len(morgan)} rows, pool has {n_pool}")
        return cls(load_encoder(checkpoint, device), formulas, morgan)

    def scores(self, rows: pd.DataFrame, cand: np.ndarray) -> np.ndarray | None:
        usable = rows[rows["adduct"].isin(set(MIST_ION))]
        if usable.empty or len(cand) == 0:
            return None
        cand_formulas = self.formulas[cand]
        preds = molecule_predictions(self.model, usable, cand_formulas)
        if not preds:
            return None
        out = candidate_scores(preds, cand_formulas, np.asarray(self.morgan[cand]))
        return None if np.isnan(out).all() else out


def self_check_max_diff(model, check_path) -> float:
    """Max |prediction - stored| over the synthetic spectra of models/mist/mist_check.npz
    (scripts/build_mist_check.py): proves a deployed copy loads and runs MIST identically."""
    check = np.load(check_path)
    worst = 0.0
    for formula, mz, precursor, expected in zip(check["formulas"], check["mz"], check["precursor"], check["expected"]):
        rows = pd.DataFrame({"ms2_mzs": [mz], "ms2_normalized_intensities": [check["intensity"]],
                             "precursor_mz": [precursor], "adduct": ["[M+H]+"]})
        got = molecule_predictions(model, rows, {str(formula)}).get(str(formula))
        if got is None:
            return float("inf")
        worst = max(worst, float(np.abs(got - expected).max()))
    return worst
