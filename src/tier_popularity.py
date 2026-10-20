"""PubChem popularity per row of the PubChem tier (sheet docs/research/2026-10-20-pubchem-channel-popularity-sheet.md),
with the definition of `src.popularity`: `log(1 + substance records) + log(1 + PubMed articles)` summed over every
CID that shares the structure's InChIKey first block.

The tier (scripts/build_pubchem_tier.py) keeps no CID or key, only PubChem's SMILES of one CID per first block, so a
row is found again by its exact SMILES (`CID-SMILES`), the CID gives the key (`CID-InChI-Key`) and the key gives every
other CID of the structure (`spread`). numpy/pandas only; the streaming is in scripts/build_tier_popularity.py."""
import numpy as np
import pandas as pd


def hashes(strings) -> np.ndarray:
    """uint64 hash of each string (pandas' fixed-key hash: the same in every process)."""
    return pd.util.hash_pandas_object(pd.Series(list(strings), dtype=object), index=False).to_numpy(np.uint64, copy=True)


class HashIndex:
    """Position of each hash in the array it was built from (the first one when a hash repeats)."""

    def __init__(self, values: np.ndarray):
        values = np.asarray(values, dtype=np.uint64)
        self.order = np.argsort(values, kind="stable")
        self.sorted = values[self.order]

    def lookup(self, query: np.ndarray) -> np.ndarray:
        query = np.asarray(query, dtype=np.uint64)
        if len(self.sorted) == 0 or len(query) == 0:
            return np.full(len(query), -1, dtype=np.int64)
        pos = np.searchsorted(self.sorted, query)
        pos[pos == len(self.sorted)] = 0
        return np.where(self.sorted[pos] == query, self.order[pos], -1).astype(np.int64)


def spread(cid_row: np.ndarray, cid_key: np.ndarray) -> np.ndarray:
    """`cid_row` (tier row per CID, -1 = none, from the SMILES match) extended to every CID whose key (`cid_key`,
    0 = none) is the key of a matched CID. A key matched by two rows keeps the row of its lowest CID."""
    matched = np.flatnonzero((cid_row >= 0) & (cid_key != 0))
    keys, first = np.unique(cid_key[matched], return_index=True)
    index = HashIndex(keys)
    out = np.full(len(cid_row), -1, dtype=np.int32)
    has_key = np.flatnonzero(cid_key != 0)
    pos = index.lookup(cid_key[has_key])
    hit = pos >= 0
    out[has_key[hit]] = cid_row[matched[first[pos[hit]]]]
    no_key = (cid_key == 0) & (cid_row >= 0)
    out[no_key] = cid_row[no_key]
    return out


def row_sums(cid_row: np.ndarray, counts: np.ndarray, n_rows: int) -> np.ndarray:
    """Per tier row, the sum of `counts` (per CID) over the CIDs mapped to it."""
    hit = np.flatnonzero(cid_row >= 0)
    return np.bincount(cid_row[hit], weights=counts[hit].astype(np.float64), minlength=n_rows).astype(np.uint64)


def term(sid, pmid) -> np.ndarray:
    return (np.log1p(np.asarray(sid, dtype=np.float64)) + np.log1p(np.asarray(pmid, dtype=np.float64))).astype(np.float16)
