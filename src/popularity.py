"""PubChem popularity prior (sheet docs/research/2026-10-17-popularity-sheet.md): how documented a structure is,
`log(1 + substance records) + log(1 + PubMed articles)` summed over the CIDs that share its InChIKey first block.
Counts from scripts/build_pubchem_popularity.py (official PubChem CID-SID / CID-PMID files; host 2026-10-14: allowed
as ranking features). A structure outside PubChem scores 0."""
from pathlib import Path

import numpy as np
import pandas as pd

FILE = "pool_popularity.parquet"


def term(sid, pmid) -> np.ndarray:
    return np.log1p(np.asarray(sid, dtype=np.float64)) + np.log1p(np.asarray(pmid, dtype=np.float64))


def load(path: Path) -> dict[str, float]:
    """{inchikey14: term}; structures with term 0 are left out (look them up with `.get(key, 0.0)`)."""
    table = pd.read_parquet(path, columns=["inchikey14", "sid_sum", "pmid_sum"])
    values = term(table["sid_sum"], table["pmid_sum"])
    keep = values > 0
    return dict(zip(table["inchikey14"].to_numpy()[keep], values[keep]))
