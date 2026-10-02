"""ISDB v5 in-silico spectra (Zenodo 14887271, CC BY 4.0; CFM-ID 4.4.7, [M+H]+ energySum) as a simulated spectral
library for the formula (decision log section 5, item 4; report A mixed +0.021 at u = 8, report B +0.0065).

A candidate with an ISDB spectrum scores the max entropy similarity of the molecule's positive query spectra
against it, centred on the mean over the window's covered candidates; an uncovered candidate scores 0, so being
in LOTUS adds nothing by itself. The library file (data/processed/isdb/isdb_library.parquet) is written by
`scripts/isdb_library_report_a.py` from the full ISDB MGF."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import fastsim, similarity, spectra_store

TOLERANCE = 0.01  # Da, as Channel 1


def clean(mz, intensity, precursor_mz) -> tuple[np.ndarray, np.ndarray]:
    return similarity.clean_spectrum(np.asarray(mz, dtype=np.float64), np.asarray(intensity, dtype=np.float64),
                                     precursor_mz=float(precursor_mz))


def query_spectra(molecule_rows: pd.DataFrame) -> list:
    """The molecule's positive-mode spectra, cleaned as Channel 1; ISDB holds [M+H]+ spectra only."""
    if "ionization_mode" in molecule_rows.columns:
        modes = molecule_rows["ionization_mode"]
    else:
        modes = [None] * len(molecule_rows)
    out = []
    for mz, it, prec, mode, adduct in zip(molecule_rows["ms2_mzs"], molecule_rows["ms2_normalized_intensities"],
                                          molecule_rows["precursor_mz"], modes, molecule_rows["adduct"]):
        if spectra_store.polarity(mode, adduct) > 0:
            spectrum = clean(mz, it, prec)
            if len(spectrum[0]):
                out.append(spectrum)
    return out


@dataclass
class SimLibrary:
    store: fastsim.PeakStore
    row_of: dict

    @classmethod
    def load(cls, path: Path) -> "SimLibrary":
        """One spectrum per inchikey14 (the first) from a parquet of inchikey14, precursor_mz, ms2_mzs,
        ms2_normalized_intensities."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_parquet(path).drop_duplicates("inchikey14")
        cleaned = [clean(m, i, p) for m, i, p in zip(frame["ms2_mzs"], frame["ms2_normalized_intensities"],
                                                     frame["precursor_mz"])]
        store = fastsim.pack_spectra([c[0] for c in cleaned], [c[1] for c in cleaned])
        return cls(store, {key: i for i, key in enumerate(frame["inchikey14"])})

    def __len__(self) -> int:
        return len(self.row_of)

    def term(self, cand_keys, queries: list) -> np.ndarray:
        """Centred similarity per candidate (0 for uncovered ones; all 0 with < 2 covered or no query)."""
        return self.term_and_coverage(cand_keys, queries)[0]

    def term_and_coverage(self, cand_keys, queries: list) -> tuple[np.ndarray, np.ndarray]:
        rows = np.array([self.row_of.get(k, -1) for k in cand_keys], dtype=np.int64)
        covered = rows >= 0
        term = np.zeros(len(rows))
        if covered.sum() < 2 or not queries:
            return term, covered
        sims = np.max([fastsim.score_many(qm, qp, self.store, rows[covered], tolerance=TOLERANCE)
                       for qm, qp in queries], axis=0)
        term[covered] = sims - sims.mean()
        return term, covered
