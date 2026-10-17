import numpy as np
import pandas as pd
import pytest

from src import popularity


def test_term_is_log1p_substances_plus_log1p_articles():
    assert popularity.term(np.array([0, 9]), np.array([0, 0])).tolist() == pytest.approx([0.0, np.log(10)])
    assert popularity.term(np.array([1]), np.array([1])).tolist() == pytest.approx([2 * np.log(2)])


def test_load_maps_inchikey14_to_the_term(tmp_path):
    path = tmp_path / "pool_popularity.parquet"
    pd.DataFrame({"inchikey14": ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB"], "sid_sum": [9, 0], "pmid_sum": [0, 0],
                  "patent_sum": [5, 0]}).to_parquet(path)
    pop = popularity.load(path)
    assert pop["AAAAAAAAAAAAAA"] == pytest.approx(np.log(10))
    assert "BBBBBBBBBBBBBB" not in pop  # zero term: left out, read as 0 like a structure outside PubChem
