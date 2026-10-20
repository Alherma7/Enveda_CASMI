import pandas as pd

from src import metric_labels as ml

SMILES = pd.Series({"A": "a", "T": "a_tautomer", "B": "b", "C": "c"})
MASS = pd.Series({"A": 100.0, "T": 100.0, "B": 100.0, "C": 120.0})
KEYS = {"a": "K1", "a_tautomer": "K1", "b": "K2", "c": "K1"}


def key_fn(smiles):
    return KEYS.get(smiles)


def test_twin_pairs_keeps_only_same_mass_candidates_with_the_answer_metric_key():
    pairs = pd.DataFrame({"molecule": ["A"] * 5, "candidate": ["A", "T", "B", "C", "T"]})
    twins = ml.twin_pairs(pairs, SMILES, MASS, key_fn)
    # A itself is not a twin, B has another key, C has the key but another mass (cannot happen for real tautomers)
    assert twins.to_dict("records") == [{"molecule": "A", "candidate": "T"}]


def test_twin_pairs_ignores_unparsable_structures():
    pairs = pd.DataFrame({"molecule": ["A"], "candidate": ["T"]})
    assert ml.twin_pairs(pairs, SMILES, MASS, lambda s: None).empty


def test_relabel_sets_label_one_on_twin_rows_of_every_draw_only():
    frame = pd.DataFrame({"group": [0, 0, 0, 1, 1], "molecule": ["A"] * 5,
                          "candidate": ["A", "T", "B", "A", "T"], "label": [1, 0, 0, 1, 0]})
    twins = pd.DataFrame({"molecule": ["A"], "candidate": ["T"]})
    out = ml.relabel(frame, twins)
    assert out["label"].tolist() == [1, 1, 0, 1, 1]
    assert frame["label"].tolist() == [1, 0, 0, 1, 0]  # input untouched
