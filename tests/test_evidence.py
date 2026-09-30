import numpy as np

from src import evidence, fragments

H, E = fragments.H_MASS, 0.00054857990


def _packed(rows):
    return np.packbits(np.array(rows, np.uint8), axis=1)


def test_columns_and_ranks():
    ethyl = 2 * 12.0 + 5 * H  # C2H5 from the C-O cut of ethanol; dimethyl ether has no fragment near it
    spectra = [(np.array([ethyl + H - E]), np.array([1.0]), True)]
    out = evidence.evidence_columns(np.array(["CCO", "COC"]), spectra, _packed([[1, 0, 1, 0], [0, 1, 0, 1]]),
                                    np.array([2.0, -2.0, 2.0, -2.0]),
                                    {"single": np.array([1.0, 0, 1, 0]), "merged": np.array([0.0, 1, 0, 1])},
                                    np.array([0.2, 0.9]))
    assert set(out) == set(evidence.EVIDENCE_FEATURES)
    assert out["frag_score"][0] > out["frag_score"][1] and out["frag_rank"][0] == 1
    assert out["fp_single"].tolist() == [2.0, 0.0] and out["fp_merged_rank"].tolist() == [2, 1]
    assert out["fp_cos"][0] > out["fp_cos"][1]
    assert out["analog_rank"].tolist() == [2, 1]


def test_missing_logits_and_bad_smiles_give_neutral_values():
    out = evidence.evidence_columns(np.array(["???", "CCO"]), [], None, None, None, np.zeros(2))
    assert out["frag_score"].tolist() == [0.0, 0.0]
    assert out["fp_single"].tolist() == [0.0, 0.0] and out["fp_single_rank"].tolist() == [2, 2]
