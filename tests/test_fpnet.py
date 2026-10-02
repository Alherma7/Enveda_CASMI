import numpy as np
import pandas as pd
import pytest
import torch

from src import fpnet
from src import spectra_store as ss


def _encoded():
    df = pd.DataFrame(
        {
            "precursor_mz": [101.0, 201.0, 151.0],
            "adduct": ["[M+H]+"] * 3,
            "ms2_mzs": [[50.0, 60.0], [300.0], [80.0]],  # row 1 has no usable peak
            "ms2_normalized_intensities": [[1.0, 0.5], [1.0], [1.0]],
        }
    )
    return ss.encode_rows(df)


def _small_model(nbits=20):
    torch.manual_seed(0)
    return fpnet.FPNet(nbits, d=32, layers=2, heads=4)


def test_forward_shapes_and_public_parameter_names():
    model = _small_model()
    out = model(*fpnet.batch_inputs(_encoded(), np.array([0, 2]), torch.device("cpu")))
    assert out.shape == (2, 20)
    names = set(model.state_dict())
    for name in ["mz_emb.inv", "nl_emb.inv", "pk.weight", "prec_emb.inv", "ad.weight", "ins.weight",
                 "gl.weight", "blocks.1.qkv.weight", "blocks.1.ff.3.weight", "norm.weight", "head.3.weight"]:
        assert name in names, name


def test_predict_logits_leaves_empty_spectra_nan_and_average_skips_them():
    model = _small_model()
    z = fpnet.predict_logits(model, _encoded(), batch_size=2)
    assert z.shape == (3, 20) and np.isnan(z[1]).all() and not np.isnan(z[[0, 2]]).any()
    by_mol = fpnet.average_by_molecule(z, np.array(["m1", "m2", "m1"], dtype=object))
    assert np.allclose(by_mol["m1"], z[[0, 2]].mean(axis=0)) and by_mol["m2"] is None


def test_checkpoint_round_trip_and_compatibility(tmp_path):
    model = _small_model()
    fpnet.save_checkpoint(tmp_path / "m.pt", model, np.arange(20))
    loaded, bits = fpnet.load_checkpoint(tmp_path / "m.pt")
    enc = _encoded()
    assert np.allclose(fpnet.predict_logits(model, enc), fpnet.predict_logits(loaded, enc), equal_nan=True)
    assert bits.tolist() == list(range(20))
    fpnet.check_compatible(loaded, np.zeros((5, 3), np.uint8))  # 20 bits -> 3 bytes
    with pytest.raises(ValueError):
        fpnet.check_compatible(loaded, np.zeros((5, 4), np.uint8))


_EXECUTED = []


class _Payload:
    """Stands in for a malicious pickle: unpickling it would append to `_EXECUTED`."""

    def __reduce__(self):
        return (_EXECUTED.append, ("ran",))


def test_load_checkpoint_refuses_arbitrary_objects(tmp_path):
    model = _small_model()
    torch.save({"model": model.state_dict(), "nbits": 20, "d": model.d, "layers": len(model.blocks),
                "heads": model.heads, "extra": _Payload()}, tmp_path / "evil.pt")
    with pytest.raises(Exception):
        fpnet.load_checkpoint(tmp_path / "evil.pt")
    assert _EXECUTED == []


def test_load_checkpoint_reads_numpy_bits_of_older_checkpoints(tmp_path):
    model = _small_model()
    torch.save({"model": model.state_dict(), "nbits": model.nbits, "d": model.d, "layers": len(model.blocks),
                "heads": model.heads, "bits": np.arange(20, dtype=np.int64),
                "extra": {"config": {"lr": 3e-4, "max_steps": None}, "exclude_libs": ["x"], "window_mrr": 0.5}},
               tmp_path / "old.pt")
    _loaded, bits = fpnet.load_checkpoint(tmp_path / "old.pt")
    assert bits.tolist() == list(range(20))


def test_molecule_logits_single_and_merged_views():
    frame = pd.DataFrame({
        "molecule_id": ["m1", "m1", "m2"],
        "precursor_mz": [201.0, 203.0, 100.0],
        "adduct": ["[M+H]+"] * 3,
        "ms2_mzs": [[50.0, 80.0], [60.0], [300.0]],
        "ms2_normalized_intensities": [[1.0, 0.5], [1.0], [1.0]],
    })
    model = _small_model()
    for view in ("single", "merged"):
        out = fpnet.molecule_logits(model, frame, view)
        assert set(out) == {"m1", "m2"} and out["m2"] is None
        assert out["m1"].shape == (20,) and np.isfinite(out["m1"]).all()
    with pytest.raises(ValueError):
        fpnet.molecule_logits(model, frame, "other")


def test_molecule_logits_batch_size_does_not_change_results():
    # CPU memory: batch 512 retained +1.4 GB of attention buffers, batch 64 +0.3 GB, same logits
    frame = pd.DataFrame({
        "molecule_id": ["m1", "m1", "m2", "m3", "m3"],
        "precursor_mz": [201.0, 203.0, 300.0, 150.0, 150.0],
        "adduct": ["[M+H]+"] * 5,
        "ms2_mzs": [[50.0, 80.0], [60.0], [100.0, 120.0], [70.0], [90.0, 95.0]],
        "ms2_normalized_intensities": [[1.0, 0.5], [1.0], [0.3, 1.0], [1.0], [1.0, 0.2]],
    })
    model = _small_model()
    for view in ("single", "merged"):
        one = fpnet.molecule_logits(model, frame, view, batch_size=1)
        big = fpnet.molecule_logits(model, frame, view, batch_size=512)
        assert set(one) == set(big)
        for key in one:
            assert np.allclose(one[key], big[key], atol=1e-5)


def _v2_model(nbits=20, max_peaks=160):
    torch.manual_seed(0)
    return fpnet.FPNet(nbits, d=32, layers=2, heads=4, version=2, max_peaks=max_peaks)


def test_v2_forward_uses_ce_known_and_n_merged():
    model = _v2_model().eval()
    inputs = list(fpnet.batch_inputs(_encoded(), np.array([0, 2]), torch.device("cpu")))
    assert model(*inputs).shape == (2, 20)
    with torch.no_grad():
        base = model(*inputs)
        inputs[9] = inputs[9] * 3  # n_merged
        assert not torch.allclose(base, model(*inputs))
    assert {"int_emb.weight", "ce_emb.inv"} <= set(model.state_dict())


def test_v1_ignores_the_v2_inputs():
    model = _small_model().eval()
    inputs = list(fpnet.batch_inputs(_encoded(), np.array([0, 2]), torch.device("cpu")))
    with torch.no_grad():
        base = model(*inputs)
        inputs[8], inputs[9] = inputs[8] * 0, inputs[9] * 3
        assert torch.allclose(base, model(*inputs))


def test_v2_checkpoint_round_trip_keeps_version_and_max_peaks(tmp_path):
    model = _v2_model()
    fpnet.save_checkpoint(tmp_path / "v2.pt", model, np.arange(20))
    loaded, _bits = fpnet.load_checkpoint(tmp_path / "v2.pt")
    assert loaded.version == 2 and loaded.max_peaks == 160
    enc = ss.encode_rows(pd.DataFrame({"precursor_mz": [101.0], "adduct": ["[M+H]+"], "ms2_mzs": [[50.0]],
                                       "ms2_normalized_intensities": [[1.0]]}), max_peaks=160)
    assert np.allclose(fpnet.predict_logits(model, enc), fpnet.predict_logits(loaded, enc))


def test_molecule_logits_encodes_with_the_model_peak_budget():
    many = list(np.linspace(30.0, 190.0, 200))
    frame = pd.DataFrame({"molecule_id": ["m1"], "precursor_mz": [201.0], "adduct": ["[M+H]+"],
                          "ms2_mzs": [many], "ms2_normalized_intensities": [list(np.linspace(1.0, 0.1, 200))]})
    for max_peaks in (128, 160):
        model = _v2_model(max_peaks=max_peaks)
        for view in ("single", "merged"):
            assert np.isfinite(fpnet.molecule_logits(model, frame, view)["m1"]).all()


def test_v2_merged_view_merges_each_polarity_separately():
    frame = pd.DataFrame({
        "molecule_id": ["m1"] * 3,
        "precursor_mz": [201.0] * 3,
        "adduct": ["[M+H]+", "[M+H]+", "[M-H]-"],
        "ionization_mode": ["positive", "positive", "negative"],
        "ms2_mzs": [[50.0, 80.0], [60.0], [70.0]],
        "ms2_normalized_intensities": [[1.0, 0.5], [1.0], [1.0]],
    })
    model = _v2_model().eval()
    out = fpnet.molecule_logits(model, frame, "merged")
    pos = fpnet.molecule_logits(model, frame.iloc[:2], "merged")["m1"]
    neg = fpnet.molecule_logits(model, frame.iloc[2:], "merged")["m1"]
    assert np.allclose(out["m1"], (pos + neg) / 2, atol=1e-5)


def test_v2_merged_inputs_cap_n_merged_at_the_training_maximum():
    frame = pd.DataFrame({"molecule_id": ["m1"] * 7, "precursor_mz": [201.0] * 7, "adduct": ["[M+H]+"] * 7,
                          "ms2_mzs": [[50.0 + i] for i in range(7)], "ms2_normalized_intensities": [[1.0]] * 7})
    assert ss.encode_merged(frame, merged_ce=True)[0].n_merged.tolist() == [ss.MAX_TRAIN_MERGE]
    assert ss.encode_merged(frame)[0].n_merged.tolist() == [7]
