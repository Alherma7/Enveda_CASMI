"""ISDB v5 in-silico spectra (Zenodo 14887271, CC BY 4.0; CFM-ID 4.4.7, energySum) as a simulated spectral
library for the formula (decision log section 5, item 4; report A mixed +0.021 at u = 8, report B +0.0065).

A candidate with an ISDB spectrum scores the max entropy similarity of the molecule's query spectra of the
library's polarity against it, centred on the mean over the window's covered candidates; an uncovered candidate
scores 0, so being in LOTUS adds nothing by itself. With several libraries (`MultiLibrary`: [M+H]+ and [M-H]-,
docs/research/2026-10-02-isdb-coverage.md) a candidate's similarity is the max over the libraries it is in whose
polarity has queries, and the centring runs over those candidates. The positive library file
(data/processed/isdb/isdb_library.parquet) is written by `scripts/isdb_library_report_a.py` from the full ISDB MGF."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src import fastsim, similarity, spectra_store

TOLERANCE = 0.01  # Da, as Channel 1


def clean(mz, intensity, precursor_mz) -> tuple[np.ndarray, np.ndarray]:
    return similarity.clean_spectrum(np.asarray(mz, dtype=np.float64), np.asarray(intensity, dtype=np.float64),
                                     precursor_mz=float(precursor_mz))


def query_spectra(molecule_rows: pd.DataFrame, polarity: float = 1.0) -> list:
    """The molecule's spectra of the given polarity (+1 / -1), cleaned as Channel 1."""
    if "ionization_mode" in molecule_rows.columns:
        modes = molecule_rows["ionization_mode"]
    else:
        modes = [None] * len(molecule_rows)
    out = []
    for mz, it, prec, mode, adduct in zip(molecule_rows["ms2_mzs"], molecule_rows["ms2_normalized_intensities"],
                                          molecule_rows["precursor_mz"], modes, molecule_rows["adduct"]):
        if spectra_store.polarity(mode, adduct) == polarity:
            spectrum = clean(mz, it, prec)
            if len(spectrum[0]):
                out.append(spectrum)
    return out


def centre(sims: np.ndarray) -> np.ndarray:
    """NaN (uncovered) -> 0; the rest minus their mean; all 0 with < 2 covered."""
    usable = ~np.isnan(sims)
    term = np.zeros(len(sims))
    if usable.sum() >= 2:
        term[usable] = sims[usable] - sims[usable].mean()
    return term


def zscore(sims: np.ndarray) -> np.ndarray:
    """NaN (uncovered) -> 0; the rest standardized over themselves; all 0 with < 2 covered or no spread."""
    usable = ~np.isnan(sims)
    out = np.zeros(len(sims))
    if usable.sum() >= 2:
        sd = sims[usable].std()
        if sd > 1e-9:
            out[usable] = (sims[usable] - sims[usable].mean()) / sd
    return out


def window_rerank(reference: np.ndarray, order: np.ndarray, terms, window: int | None = None) -> np.ndarray:
    """`reference` + sum of weight * zscore(similarities) over `terms` = [(weight, similarities), ...], applied to
    the first `window` candidates of `order` (the reference ranking) only: the z-scores run over those candidates and
    the rest keep their reference order below all of them, as a simulator run on the top of the list at inference
    would do. `window` None = every candidate."""
    reference = np.asarray(reference, dtype=np.float64)
    order = np.asarray(order)
    top = order if window is None else order[:window]
    out = reference.copy()
    out[top] = reference[top] + sum(weight * zscore(np.asarray(sims, dtype=np.float64)[top]) for weight, sims in terms)
    rest = order[len(top):]
    if len(rest):
        out[rest] = reference[rest] - max(reference[rest].max() - out[top].min(), 0.0) - 1.0
    return out


@dataclass
class SimLibrary:
    store: fastsim.PeakStore
    row_of: dict
    polarity: float = 1.0

    @classmethod
    def load(cls, path: Path) -> "SimLibrary":
        """One spectrum per inchikey14 (the first) from a parquet of inchikey14, precursor_mz, ms2_mzs,
        ms2_normalized_intensities and optionally polarity (+1 / -1, constant; absent = +1)."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        frame = pd.read_parquet(path).drop_duplicates("inchikey14")
        polarity = 1.0
        if "polarity" in frame.columns and len(frame):
            values = frame["polarity"].unique()
            if len(values) != 1:
                raise ValueError(f"{path}: mixed polarities {values}")
            polarity = float(values[0])
        cleaned = [clean(m, i, p) for m, i, p in zip(frame["ms2_mzs"], frame["ms2_normalized_intensities"],
                                                     frame["precursor_mz"])]
        store = fastsim.pack_spectra([c[0] for c in cleaned], [c[1] for c in cleaned])
        return cls(store, {key: i for i, key in enumerate(frame["inchikey14"])}, polarity)

    def __len__(self) -> int:
        return len(self.row_of)

    def queries(self, molecule_rows: pd.DataFrame) -> list:
        return query_spectra(molecule_rows, self.polarity)

    def similarities(self, cand_keys, queries: list) -> tuple[np.ndarray, np.ndarray]:
        """(max similarity over `queries` per candidate, NaN for uncovered or without queries; covered mask)."""
        rows = np.array([self.row_of.get(k, -1) for k in cand_keys], dtype=np.int64)
        covered = rows >= 0
        sims = np.full(len(rows), np.nan)
        if queries and covered.any():
            sims[covered] = np.max([fastsim.score_many(qm, qp, self.store, rows[covered], tolerance=TOLERANCE)
                                    for qm, qp in queries], axis=0)
        return sims, covered

    def max_similarities(self, cand_keys, queries: list) -> np.ndarray:
        """Uncentred similarity per candidate, NaN for uncovered ones or without queries."""
        return self.similarities(cand_keys, queries)[0]

    def term(self, cand_keys, queries: list) -> np.ndarray:
        """Centred similarity per candidate (0 for uncovered ones; all 0 with < 2 covered or no query)."""
        return self.term_and_coverage(cand_keys, queries)[0]

    def term_and_coverage(self, cand_keys, queries: list) -> tuple[np.ndarray, np.ndarray]:
        sims, covered = self.similarities(cand_keys, queries)
        return centre(sims), covered


@dataclass
class MultiLibrary:
    """Several `SimLibrary`s; queries go to the libraries of their polarity, a candidate's similarity is the max
    over the libraries that cover it and have queries, centred once over those candidates."""
    libraries: tuple

    def __len__(self) -> int:
        return len(set().union(*(lib.row_of for lib in self.libraries)))

    def queries(self, molecule_rows: pd.DataFrame) -> list:
        return [lib.queries(molecule_rows) for lib in self.libraries]

    def term(self, cand_keys, queries: list) -> np.ndarray:
        return self.term_and_coverage(cand_keys, queries)[0]

    def _similarities(self, cand_keys, queries: list) -> tuple[np.ndarray, np.ndarray]:
        parts = [lib.similarities(cand_keys, q) for lib, q in zip(self.libraries, queries)]
        stacked = np.vstack([p[0] for p in parts])
        usable = ~np.isnan(stacked).all(axis=0)
        sims = np.full(len(usable), np.nan)
        sims[usable] = np.nanmax(stacked[:, usable], axis=0)
        return sims, np.any([p[1] for p in parts], axis=0)

    def max_similarities(self, cand_keys, queries: list) -> np.ndarray:
        """Uncentred max over the libraries with queries; NaN where none of them covers the candidate."""
        return self._similarities(cand_keys, queries)[0]

    def term_and_coverage(self, cand_keys, queries: list) -> tuple[np.ndarray, np.ndarray]:
        """`queries`: one list per library, as `queries` returns. Coverage = in any library."""
        sims, covered = self._similarities(cand_keys, queries)
        return centre(sims), covered


def load(paths) -> "SimLibrary | MultiLibrary":
    """One path -> `SimLibrary`; several -> `MultiLibrary` in the given order."""
    if isinstance(paths, (str, Path)):
        return SimLibrary.load(paths)
    paths = list(paths)
    if len(paths) == 1:
        return SimLibrary.load(paths[0])
    return MultiLibrary(tuple(SimLibrary.load(p) for p in paths))
