import numpy as np

from src import isdb

MGF = """BEGIN IONS
CHARGE=1+
IONMODE=positive
ADDUCT=[M+H]+
INCHIKEY=AAAAAAAAAAAAAA-UHFFFAOYSA-N
PRECURSOR_MZ=301.1
51.0 20.0
120.5 100.0
END IONS

BEGIN IONS
INCHIKEY=BBBBBBBBBBBBBB-UHFFFAOYSA-N
PRECURSOR_MZ=200.0
END IONS

BEGIN IONS
PRECURSOR_MZ=150.0
60.0 100.0
END IONS
"""


def test_parse_mgf_rows_and_skips(tmp_path):
    path = tmp_path / "x.mgf"
    path.write_text(MGF)
    frame, skipped = isdb.parse_mgf(path)
    assert skipped == 2 and len(frame) == 1
    row = frame.iloc[0]
    assert row["inchikey14"] == "AAAAAAAAAAAAAA" and row["ingest_lib"] == "isdb"
    assert row["adduct"] == "[M+H]+" and row["ionization_mode"] == "positive"
    assert row["instrument_type"] == isdb.INSTRUMENT and row["collision_energy_ev"] is None
    assert row["precursor_mz"] == 301.1
    assert np.allclose(row["ms2_mzs"], [51.0, 120.5]) and np.allclose(row["ms2_normalized_intensities"], [0.2, 1.0])


def test_parse_mgf_reads_negative_mode_records(tmp_path):
    path = tmp_path / "neg.mgf"
    path.write_text("BEGIN IONS\nIONMODE=negative\nADDUCT=[M-H]-\nINCHIKEY=CCCCCCCCCCCCCC-UHFFFAOYSA-N\n"
                    "PRECURSOR_MZ=299.1\n80.0 50.0\n90.0 100.0\nEND IONS\n")
    frame, skipped = isdb.parse_mgf(path)
    assert skipped == 0 and frame.iloc[0]["adduct"] == "[M-H]-" and frame.iloc[0]["ionization_mode"] == "negative"
