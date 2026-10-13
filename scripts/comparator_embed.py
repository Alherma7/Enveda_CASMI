"""One MS2DeepScore embedding per spectrum of data/processed/comparator/spectra.parquet (step 2 of
`scripts/comparator_premise.py`). Runs in an environment that has `ms2deepscore` (not the project's one):

    <isolated python> scripts/comparator_embed.py <path to ms2deepscore_model.pt>

Model: "Dual mode MS2Deepscore model", Zenodo 10.5281/zenodo.13897744 (CC BY 4.0). Its file is a legacy pickle, loaded
as its README says (allow_legacy=True); the sha256 is checked first. Writes embeddings.npy and embedding_index.parquet.

Each spectrum goes through the peak cleaning the model was trained with (matchms CLEAN_PEAKS without the filters that
only discard whole spectra): the model takes the square root of every 0.1 Da bin, so the hundreds of sub-1 % peaks of a
timsTOF spectrum otherwise swamp it. `--raw` skips the cleaning: that is how the premise was first run on 2026-10-13
(report A +0.015, test instrument +0.030, "does not pass"), found by an independent audit the same day.
"""
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from matchms import Spectrum
from matchms.filtering import (normalize_intensities, reduce_to_number_of_peaks, remove_noise_below_frequent_intensities,
                               remove_peaks_relative_to_precursor_mz, select_by_mz, select_by_relative_intensity)
from ms2deepscore import MS2DeepScore
from ms2deepscore.models import load_model

OUT = Path(__file__).resolve().parents[1] / "data" / "processed" / "comparator"
SHA256 = "adfc6c4d009c6ec839a8990e730393b858a300d8653506208e6e5fc000575b06"  # ms2deepscore_model.pt, record v2
BATCH = 2000


def clean(spectrum):
    """The peak-level steps of matchms' CLEAN_PEAKS, in its order; None when nothing is left."""
    spectrum = normalize_intensities(spectrum)
    spectrum = select_by_mz(spectrum, mz_from=0, mz_to=1000)
    spectrum = select_by_relative_intensity(spectrum, intensity_from=0.001)
    spectrum = remove_peaks_relative_to_precursor_mz(spectrum)
    spectrum = reduce_to_number_of_peaks(spectrum, n_max=1000)
    return remove_noise_below_frequent_intensities(spectrum)


def main():
    t0 = time.time()
    raw_only = "--raw" in sys.argv[2:]
    path = Path(sys.argv[1])
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise SystemExit(f"{path} is not the expected model file")
    scorer = MS2DeepScore(load_model(path, allow_legacy=True), progress_bar=False)
    frame = pd.read_parquet(OUT / "spectra.parquet")
    parts, emptied = [], 0
    for start in range(0, len(frame), BATCH):
        chunk = frame.iloc[start:start + BATCH]
        spectra = []
        for mz, inten, precursor, mode in zip(chunk["mzs"], chunk["intensities"], chunk["precursor_mz"], chunk["ionmode"]):
            mz, inten = np.asarray(mz, dtype=float), np.asarray(inten, dtype=float)
            order = np.argsort(mz, kind="stable")
            spectrum = Spectrum(mz=mz[order], intensities=inten[order],
                                metadata={"precursor_mz": float(precursor), "ionmode": mode})
            cleaned = None if raw_only else clean(spectrum)
            if cleaned is None or not len(cleaned.peaks.mz):  # nothing survives the cleaning: keep the raw peaks
                emptied += int(not raw_only)
                cleaned = spectrum
            spectra.append(cleaned)
        parts.append(np.asarray(scorer.get_embedding_array(spectra), dtype=np.float32))
        print(f"[{time.time() - t0:5.0f}s] {min(start + BATCH, len(frame)):,}/{len(frame):,} spectra", flush=True)
    embeddings = np.vstack(parts)
    if not np.isfinite(embeddings).all() or len(embeddings) != len(frame):
        raise SystemExit("embeddings are not finite or do not cover every spectrum")
    np.save(OUT / "embeddings.npy", embeddings)
    frame[["position"]].to_parquet(OUT / "embedding_index.parquet", index=False)
    print(f"wrote {embeddings.shape} to {OUT} ({'raw peaks' if raw_only else f'cleaned; {emptied:,} spectra kept raw'})")


if __name__ == "__main__":
    main()
