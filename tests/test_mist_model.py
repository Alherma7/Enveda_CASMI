import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from src import mist_view

CHECKPOINT = Path("models/mist/mist_msg.pt")


def toy_batch(n_spectra=3, n_peaks=5, seed=0):
    rng = np.random.default_rng(seed)
    forms = torch.tensor(rng.integers(0, 4, size=(n_spectra, n_peaks, 18)), dtype=torch.float32)
    types_ = torch.zeros((n_spectra, n_peaks), dtype=torch.long)
    types_[:, -1] = 3  # last row is the root formula (cls "ms1")
    return {"types": types_, "form_vec": forms, "ion_vec": torch.zeros((n_spectra, n_peaks)),
            "intens": torch.rand((n_spectra, n_peaks)), "names": ["x"] * n_spectra,
            "num_peaks": torch.full((n_spectra,), n_peaks, dtype=torch.long),
            "instruments": torch.zeros(n_spectra)}


def test_build_encoder_outputs_4096_probabilities():
    torch.manual_seed(0)
    model = mist_view.build_encoder().eval()
    with torch.no_grad():
        out, _aux = model(toy_batch())
    assert out.shape == (3, 4096)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


@pytest.mark.skipif("FRIGID_SRC" not in os.environ, reason="set FRIGID_SRC to a FRIGID checkout")
def test_vendored_encoder_matches_frigid_original():
    root = Path(os.environ["FRIGID_SRC"]) / "src" / "mist"
    package = types.ModuleType("mist")
    package.__path__ = [str(root)]  # skip mist/__init__ (it imports the data stack)
    sys.modules.setdefault("mist", package)
    from mist.models import SpectraEncoderGrowing

    torch.manual_seed(0)
    ours = mist_view.build_encoder().eval()
    theirs = SpectraEncoderGrowing(**mist_view.MSG_ENCODER_CONFIG).eval()
    theirs.load_state_dict(ours.state_dict(), strict=True)
    batch = toy_batch()
    with torch.no_grad():
        assert torch.allclose(ours(batch)[0], theirs(batch)[0], atol=1e-6)


@pytest.mark.skipif(not CHECKPOINT.exists(), reason="models/mist/mist_msg.pt not extracted")
def test_checkpoint_loads_strictly():
    model = mist_view.load_encoder(CHECKPOINT)
    assert not model.training
    with torch.no_grad():
        out, _aux = model(toy_batch())
    assert out.shape == (3, 4096)
