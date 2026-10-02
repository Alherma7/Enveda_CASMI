import numpy as np
import pandas as pd
import pytest

from src import channel2, simlib


def _library(tmp_path):
    frame = pd.DataFrame({
        "inchikey14": ["AAA", "BBB", "CCC"],
        "precursor_mz": [301.0, 301.0, 301.0],
        "ms2_mzs": [[100.0, 150.0], [100.0, 200.0], [120.0, 250.0]],
        "ms2_normalized_intensities": [[1.0, 0.5], [1.0, 0.5], [1.0, 0.5]],
    })
    frame.to_parquet(tmp_path / "lib.parquet")
    return simlib.SimLibrary.load(tmp_path / "lib.parquet")


def _rows(mode="positive", adduct="[M+H]+"):
    return pd.DataFrame({"ms2_mzs": [[100.0, 150.0]], "ms2_normalized_intensities": [[1.0, 0.5]],
                         "precursor_mz": [301.0], "ionization_mode": [mode], "adduct": [adduct]})


def test_term_is_centred_over_covered_candidates_and_zero_elsewhere(tmp_path):
    lib = _library(tmp_path)
    term = lib.term(np.array(["AAA", "BBB", "ZZZ", "CCC"], dtype=object), simlib.query_spectra(_rows()))
    assert term[2] == 0.0
    covered = term[[0, 1, 3]]
    assert abs(covered.mean()) < 1e-12 and covered[0] > covered[1] > covered[2]


def test_negative_queries_and_thin_coverage_give_no_term(tmp_path):
    lib = _library(tmp_path)
    keys = np.array(["AAA", "BBB"], dtype=object)
    assert not simlib.query_spectra(_rows("negative", "[M-H]-"))
    assert (lib.term(keys, simlib.query_spectra(_rows("negative", "[M-H]-"))) == 0).all()
    assert (lib.term(np.array(["AAA", "ZZZ"], dtype=object), simlib.query_spectra(_rows())) == 0).all()


def test_combined_score_adds_u_times_term_to_ungated_candidates_only():
    params = channel2.Channel2Params(w=16.0, gate_tau=0.8, v=0.0, u=8.0)
    lib = np.array([0.9, 0.1, 0.0])
    term = np.array([0.5, 0.5, -0.5])
    base = channel2.combined_score(lib, np.zeros(3), dataclasses_replace(params, u=0.0))
    out = channel2.combined_score(lib, np.zeros(3), params, sim_term=term)
    assert out[0] == base[0]                                  # gated: unchanged
    assert np.allclose(out[1:] - base[1:], [4.0, -4.0])


def dataclasses_replace(params, **kw):
    import dataclasses
    return dataclasses.replace(params, **kw)


def test_shipped_params_leave_the_term_off():
    assert channel2.SHIPPED_PARAMS.u == 0.0


def test_load_rejects_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        simlib.SimLibrary.load(tmp_path / "nope.parquet")
