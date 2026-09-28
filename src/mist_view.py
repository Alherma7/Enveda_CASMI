"""MIST as a second spectrum -> fingerprint view (spec 2026-09-28-mist-view-design.md). The encoder
code is FRIGID's (src/mist_model.py, Apache 2.0, see NOTICE_MIST); the checkpoint mist_msg.pt is
CC BY-NC 4.0 and never committed (models/mist/)."""
from pathlib import Path

import numpy as np
import torch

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


# our adduct names -> MIST's ION_LST names; every other adduct (all negative ones) is not usable
MIST_ION = {"[M+H]+": "[M+H]+", "[M+NH4]+": "[M+H3N+H]+", "[M-H2O+H]+": "[M-H2O+H]+",
            "[M-2H2O+H]+": "[M-H4O2+H]+", "[M+Na]+": "[M+Na]+", "[M+K]+": "[M+K]+"}
# MIST's assign_subformulae defaults (samgoldman97/mist main_v2); plan Task 3 checks them on MSG's own JSON
MASS_DIFF_PPM, INTEN_THRESH, MAX_PEAKS = 20.0, 0.001, 50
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


def featurize(tree: dict) -> dict:
    """FRIGID PeakFormula._featurize at inference (no augmentation, cls "ms1", float intensities)."""
    table = tree["output_tbl"]
    forms = [mist_model.formula_to_dense(f) for f in table["formula"]] + [mist_model.formula_to_dense(tree["cand_form"])]
    return {
        "form_vec": np.array(forms),
        "frag_intens": np.array(list(table["ms2_inten"]) + [1.0]),
        "ion_vec": [mist_model.get_ion_idx(i) for i in table["ions"]] + [mist_model.get_ion_idx(tree["cand_ion"])],
        "peak_type": np.array([PEAK_TYPE_FRAG] * len(table["formula"]) + [PEAK_TYPE_CLS]),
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
