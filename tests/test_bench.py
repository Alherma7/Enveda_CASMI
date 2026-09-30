import numpy as np
import pandas as pd
import pytest

from src import bench


def _frame(rows):
    """rows: (group, molecule, label, mass_error_da, lib, analog_score, fp_z)"""
    df = pd.DataFrame(rows, columns=["group", "molecule", "label", "mass_error_da", "lib", "analog_score", "fp_z"])
    df["draw"] = 0
    df["formula_score"] = bench.formula_scores(df, 4.0)
    return df


def test_formula_scores_matches_shipped_formula():
    df = _frame([(0, "A", 1, 0.001, 0.2, 0.5, 1.0)])
    assert bench.formula_scores(df, 4.0)[0] == pytest.approx(0.2 + 16 * 0.5 + 4 * 1.0)
    assert bench.formula_scores(df, 0.0)[0] == pytest.approx(0.2 + 16 * 0.5)


def test_same_formula_uses_truth_mass_error_per_group():
    df = _frame([
        (0, "A", 0, 0.0010, 0, 0, 0), (0, "A", 1, 0.0010, 0, 0, 0), (0, "A", 0, 0.0030, 0, 0, 0),
        (1, "B", 0, 0.0030, 0, 0, 0), (1, "B", 1, 0.0020, 0, 0, 0),
    ])
    assert bench.same_formula_as_truth(df).tolist() == [True, True, False, False, True]


def test_group_without_truth_is_never_same_formula():
    df = _frame([(0, "A", 0, 0.001, 0, 0, 0), (0, "A", 0, 0.001, 0, 0, 0)])
    assert not bench.same_formula_as_truth(df).any()


def test_build_panel_keeps_truth_and_top_k_wrong_isomers():
    rows = [(0, "A", 1, 0.001, 0, 0, 0.0)]
    rows += [(0, "A", 0, 0.001, 0, 0, float(s)) for s in range(5)]      # 5 isomers, fp_z 0..4
    rows += [(0, "A", 0, 0.004, 0, 0, 9.0)]                              # other formula, best score
    df = _frame(rows)
    panel = bench.build_panel(df, df["formula_score"].to_numpy(), k=2)
    assert sorted(panel["fp_z"].tolist()) == [0.0, 3.0, 4.0]             # truth + the 2 best isomers
    assert panel["label"].sum() == 1


def test_build_panel_drops_groups_without_rivals_or_truth():
    df = _frame([
        (0, "A", 1, 0.001, 0, 0, 0), (0, "A", 0, 0.004, 0, 0, 0),         # truth alone in its formula
        (1, "B", 0, 0.001, 0, 0, 0), (1, "B", 0, 0.001, 0, 0, 0),         # no truth
        (2, "C", 1, 0.002, 0, 0, 0), (2, "C", 0, 0.002, 0, 0, 1),         # a real panel
    ])
    panel = bench.build_panel(df, df["formula_score"].to_numpy())
    assert panel["group"].unique().tolist() == [2]


def test_build_panel_with_all_tied_scores_is_well_defined():
    df = _frame([(0, "A", 1, 0.001, 0, 0, 0), (0, "A", 0, 0.001, 0, 0, 0), (0, "A", 0, 0.001, 0, 0, 0)])
    panel = bench.build_panel(df, np.zeros(len(df)))
    assert len(panel) == 3


def test_molecule_sources_maps_dominant_library_and_report_a():
    meta = pd.DataFrame({"inchikey14": ["A", "A", "A", "B", "C", "D"],
                         "ingest_lib": ["gnps", "gnps", "riken", "mona", "massbank", "drug_plus"]})
    cohorts = {"tuning": ["A", "B", "D"], "report_b": ["C"], "report_a": ["E"]}
    src = bench.molecule_sources(meta, cohorts)
    assert src.to_dict() == {"A": "gnps", "B": "mona+msdial", "C": "massbank", "E": "timstof_np"}


def test_class1_weights_match_target_and_handle_empty_bins():
    groups1 = pd.DataFrame({"group": [10, 11, 12, 13], "truth_lib": [1.0, 1.0, 1.0, 0.4]})
    target = np.array([0.4, 0.4, 0.75, 0.75])                          # half 0.3-0.5, half 0.7-0.8
    w = bench.class1_weights(groups1, target)
    assert w.sum() == pytest.approx(4.0)
    assert w[13] > 0 and w[10] == 0.0                                  # >=0.95 bin absent in target


def test_weighted_mean_and_lb_se():
    assert bench.weighted_mean(pd.Series([1.0, 0.0], index=[1, 2]), None) == 0.5
    assert bench.weighted_mean(pd.Series([1.0, 0.0], index=[1, 2]), pd.Series([3.0, 1.0], index=[1, 2])) == 0.75
    diff = np.array([0.1, -0.1] * 50)
    assert bench.lb_paired_se(diff, n_public=100) == pytest.approx(np.std(diff, ddof=1) / 10)


def test_lb_paired_se_single_draw_uses_within_draw_variance():
    # two draws; molecule means cancel the draw-to-draw swing, the single-draw SE must not
    diff = pd.Series([0.2, -0.2, -0.2, 0.2], index=pd.MultiIndex.from_tuples([("A", 0), ("B", 0), ("A", 1), ("B", 1)]))
    expected = np.sqrt(np.mean([np.var([0.2, -0.2], ddof=1), np.var([-0.2, 0.2], ddof=1)])) / np.sqrt(100)
    assert bench.lb_paired_se_single_draw(diff, n_public=100) == pytest.approx(expected)
    assert bench.lb_paired_se(diff.groupby(level=0).mean().to_numpy(), n_public=100) == 0.0
