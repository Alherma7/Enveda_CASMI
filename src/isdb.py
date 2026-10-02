"""ISDB v5 in-silico spectra (Zenodo 14887271, CC BY 4.0; CFM-ID 4.4.7) as train-like rows for FPNet training
(spec 2026-09-30-fpnet-isdb-design.md). One MGF record = one spectrum of one structure ([M+H]+ or [M-H]-, from ADDUCT /
IONMODE; [M+H]+ / positive when absent)."""
from pathlib import Path

import numpy as np
import pandas as pd

INSTRUMENT = "in-silico CFM-ID 4"  # instrument family "other", never timsTOF


def _row(record: dict, mz: list, it: list):
    it = np.asarray(it, dtype=np.float64)
    return {"inchikey14": record["INCHIKEY"][:14], "ingest_lib": "isdb", "precursor_mz": float(record["PRECURSOR_MZ"]),
            "adduct": record.get("ADDUCT", "[M+H]+"), "instrument_type": INSTRUMENT,
            "ionization_mode": record.get("IONMODE", "positive"),
            "collision_energy_ev": None, "ms2_mzs": np.asarray(mz, dtype=np.float64),
            "ms2_normalized_intensities": it / it.max()}


def parse_mgf(path: Path) -> tuple[pd.DataFrame, int]:
    """Rows in STORE_COLUMNS form and the number of skipped records (no INCHIKEY / precursor, no usable peak,
    malformed peak line)."""
    rows, skipped = [], 0
    record, mz, it, bad = None, [], [], False
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if line == "BEGIN IONS":
                record, mz, it, bad = {}, [], [], False
            elif line == "END IONS":
                ok = (record is not None and not bad and len(record.get("INCHIKEY", "")) >= 14
                      and "PRECURSOR_MZ" in record and mz and max(it) > 0)
                if ok:
                    rows.append(_row(record, mz, it))
                else:
                    skipped += 1
                record = None
            elif record is not None and line:
                if "=" in line and not line[0].isdigit():
                    key, _, value = line.partition("=")
                    record[key] = value
                else:
                    parts = line.split()
                    try:
                        mz.append(float(parts[0]))
                        it.append(float(parts[1]))
                    except (IndexError, ValueError):
                        bad = True
    return pd.DataFrame(rows), skipped
