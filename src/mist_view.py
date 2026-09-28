"""MIST as a second spectrum -> fingerprint view (spec 2026-09-28-mist-view-design.md). The encoder
code is FRIGID's (src/mist_model.py, Apache 2.0, see NOTICE_MIST); the checkpoint mist_msg.pt is
CC BY-NC 4.0 and never committed (models/mist/)."""
from pathlib import Path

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
