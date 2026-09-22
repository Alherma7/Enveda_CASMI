"""CASMI 2017 external evaluation set, "use B" (spec amendment 2026-09-21, point 2b).

Cross-instrument Class-1 test: 149 molecules already in the competition's
train set, measured independently by CASMI 2017 (Waters SYNAPT LC-ESI-QTOF)
on a different instrument than train's own libraries. Structures stay in
the reference library (nothing is held out); the CASMI spectra are the
query evidence. See [[reference_casmi2017_external_data]] (project memory)
for the download provenance and format quirks this module works around.

Format quirks (per `data/external/casmi2017/`): one spectrum per MGF file.
`PEPMASS` is populated for challenges 46-243 but empty for challenges 1-45,
where the precursor is the MS1 scan's base peak (highest-intensity peak)
instead. `CHARGE` gives polarity but not adduct type; the organizers
documented both files as ambiguous between several adducts per polarity
([M+H]+/[M+Na]+/[M+NH4]+ positive, [M-H]-/[M+Cl]-/[M+FA-H]- negative) with
no per-challenge indicator of which. This module assumes the single most
common adduct per polarity ([M+H]+ / [M-H]-, both in `config.ADDUCTS`) --
a real limitation: any challenge measured on a different adduct gets the
wrong neutral mass and will not recover via Channel 1.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

CASMI2017_DIR = config.PROJECT_ROOT / "data" / "external" / "casmi2017"
_MSMS_1_45 = CASMI2017_DIR / "challenges-001-045-msms-mgf-20170908" / "casmi2017"
_MSMS_46_243 = CASMI2017_DIR / "challenges-046-243-msms-mgf-20170522" / "casmi2017"
_MS1_1_45 = CASMI2017_DIR / "challenges-001-045-ms-mgf-20170908" / "casmi2017"
_OVERLAP_CSV = CASMI2017_DIR / "casmi2017_overlap_with_train.csv"

_PEAK_LINE = re.compile(r"^-?\d+\.\d+\s+-?\d+\.?\d*$")


def _parse_mgf(path: Path) -> tuple[float | None, int | None, np.ndarray, np.ndarray]:
    """Parse a single-spectrum MGF file into `(pepmass, charge_sign, mz, intensities)`.
    `pepmass` is `None` if the field is empty; `charge_sign` is `+1`/`-1`."""
    pepmass = None
    charge_sign = None
    mzs, intensities = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("PEPMASS="):
                val = line.split("=", 1)[1].strip()
                pepmass = float(val) if val else None
            elif line.startswith("CHARGE="):
                val = line.split("=", 1)[1].strip()
                charge_sign = -1 if "-" in val else 1
            elif _PEAK_LINE.match(line):
                mz_str, int_str = line.split()
                mzs.append(float(mz_str))
                intensities.append(float(int_str))
    return pepmass, charge_sign, np.array(mzs), np.array(intensities)


def load_casmi2017_use_b(overlap_csv_path: Path = _OVERLAP_CSV) -> pd.DataFrame:
    """Build the "use B" query set: every CASMI 2017 challenge whose molecule
    is already in train (`en_train` in `overlap_csv_path`, 220 challenges /
    149 unique molecules). Returns a DataFrame with the columns
    `channel1.predict_channel1` expects (`molecule_id`, `precursor_mz`,
    `adduct`, `ms2_mzs`, `ms2_normalized_intensities`), plus `challenge` for
    traceability. Molecules measured by more than one challenge get one row
    per challenge; `predict_channel1` aggregates them by `molecule_id`."""
    overlap = pd.read_csv(overlap_csv_path)
    in_train = overlap[overlap["en_train"]]

    rows = []
    for _, r in in_train.iterrows():
        challenge = r["Challenge"]
        challenge_num = int(challenge.split("-")[1])
        msms_dir = _MSMS_1_45 if challenge_num <= 45 else _MSMS_46_243
        msms_path = msms_dir / f"{challenge}-msms.mgf"

        pepmass, charge_sign, mzs, intensities = _parse_mgf(msms_path)
        if pepmass is None:
            ms1_pepmass, _, ms1_mzs, ms1_intensities = _parse_mgf(_MS1_1_45 / f"{challenge}-ms.mgf")
            pepmass = (
                ms1_pepmass
                if ms1_pepmass is not None
                else float(ms1_mzs[np.argmax(ms1_intensities)])
            )

        adduct = "[M+H]+" if charge_sign == 1 else "[M-H]-"
        rows.append(
            {
                "molecule_id": r["inchikey14"],
                "challenge": challenge,
                "precursor_mz": pepmass,
                "adduct": adduct,
                "ms2_mzs": mzs,
                "ms2_normalized_intensities": intensities,
            }
        )

    return pd.DataFrame(rows)
