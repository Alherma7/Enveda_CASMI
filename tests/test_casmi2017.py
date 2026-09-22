import numpy as np
import pandas as pd
import pytest

from src import casmi2017


def _write_mgf(path, pepmass="", charge="1+", peaks=((100.0, 10.0), (200.0, 5.0))):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "NAME=test.mgf",
        "SOURCE_INSTRUMENT=LC-ESI-QTOF",
        "BEGIN IONS",
        f"PEPMASS={pepmass}",
        "RTINSECONDS=-1",
        f"CHARGE={charge}",
        "TITLE=Scan Number: 1",
        "SCANS=1",
    ]
    for mz, intensity in peaks:
        lines.append(f"{mz}\t{intensity}")
    lines.append("END IONS")
    path.write_text("\n".join(lines), encoding="utf-8")


def test_parse_mgf_reads_pepmass_charge_and_peaks(tmp_path):
    mgf_path = tmp_path / "challenge-001-msms.mgf"
    _write_mgf(mgf_path, pepmass="508.2916", charge="1-", peaks=((332.1937, 48.1), (490.2805, 8769.3)))

    pepmass, charge_sign, mzs, intensities = casmi2017._parse_mgf(mgf_path)

    assert pepmass == pytest.approx(508.2916)
    assert charge_sign == -1
    np.testing.assert_array_equal(mzs, [332.1937, 490.2805])
    np.testing.assert_array_equal(intensities, [48.1, 8769.3])


def test_parse_mgf_returns_none_pepmass_when_empty(tmp_path):
    mgf_path = tmp_path / "challenge-001-msms.mgf"
    _write_mgf(mgf_path, pepmass="", charge="1+")

    pepmass, charge_sign, mzs, intensities = casmi2017._parse_mgf(mgf_path)

    assert pepmass is None
    assert charge_sign == 1


def test_parse_mgf_handles_prefix_charge_notation(tmp_path):
    mgf_path = tmp_path / "challenge-001-msms.mgf"
    _write_mgf(mgf_path, pepmass="100.0", charge="-1")

    _, charge_sign, _, _ = casmi2017._parse_mgf(mgf_path)

    assert charge_sign == -1


def test_load_casmi2017_use_b_builds_query_df_with_pepmass_and_base_peak_fallback(tmp_path, monkeypatch):
    msms_1_45 = tmp_path / "msms_1_45"
    msms_46_243 = tmp_path / "msms_46_243"
    ms1_1_45 = tmp_path / "ms1_1_45"

    # challenge-001: no PEPMASS in msms -> falls back to MS1 base peak (100.0, the more intense peak)
    _write_mgf(msms_1_45 / "challenge-001-msms.mgf", pepmass="", charge="1+", peaks=((50.0, 1.0), (60.0, 2.0)))
    _write_mgf(ms1_1_45 / "challenge-001-ms.mgf", pepmass="", charge="1+", peaks=((100.0, 100.0), (101.0, 18.4)))

    # challenge-046: PEPMASS present in msms, negative mode
    _write_mgf(msms_46_243 / "challenge-046-msms.mgf", pepmass="508.2916", charge="1-", peaks=((332.1937, 48.1),))

    overlap_csv = tmp_path / "overlap.csv"
    pd.DataFrame(
        {
            "Challenge": ["challenge-001", "challenge-046", "challenge-999"],
            "inchikey14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB", "CCCCCCCCCCCCCC"],
            "en_train": [True, True, False],  # challenge-999 excluded: not in train
        }
    ).to_csv(overlap_csv, index=False)

    monkeypatch.setattr(casmi2017, "_MSMS_1_45", msms_1_45)
    monkeypatch.setattr(casmi2017, "_MSMS_46_243", msms_46_243)
    monkeypatch.setattr(casmi2017, "_MS1_1_45", ms1_1_45)

    query_df = casmi2017.load_casmi2017_use_b(overlap_csv_path=overlap_csv)

    assert len(query_df) == 2
    assert set(query_df["molecule_id"]) == {"AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"}

    row_001 = query_df[query_df["challenge"] == "challenge-001"].iloc[0]
    assert row_001["precursor_mz"] == pytest.approx(100.0)  # MS1 base peak, not the 2nd/less intense peak
    assert row_001["adduct"] == "[M+H]+"

    row_046 = query_df[query_df["challenge"] == "challenge-046"].iloc[0]
    assert row_046["precursor_mz"] == pytest.approx(508.2916)
    assert row_046["adduct"] == "[M-H]-"
