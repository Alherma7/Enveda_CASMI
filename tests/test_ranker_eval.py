import numpy as np
import pandas as pd
import pytest

from src import ranker_eval
from tests.test_ranker import synthetic


def _groups(frame):
    g = frame.groupby("group").agg(molecule=("molecule", "first"), draw=("draw", "first")).reset_index()
    g["cohort"] = "tuning"
    g["truth_in_candidates"] = True
    g["formula_rr"] = 0.0
    g["n_candidates"] = 10
    return g


def test_assign_folds_is_balanced_and_deterministic():
    mols = [f"m{i}" for i in range(23)] * 2
    a, b = ranker_eval.assign_folds(mols), ranker_eval.assign_folds(mols)
    assert a == b and set(a) == set(mols)
    sizes = np.bincount(list(a.values()))
    assert sizes.max() - sizes.min() <= 1


def test_group_rr_with_gate_and_top_k():
    frame = pd.DataFrame({
        "group": [0, 0, 0, 1, 1],
        "label": [0, 1, 0, 1, 0],
        "lib": [0.9, 0.0, 0.0, 0.0, 0.0],
        "mass_error_da": [0.0, 0.0, 0.0, 0.0, 0.0],
    })
    scores = np.array([-1.0, 5.0, 1.0, 0.0, 3.0])
    rr = ranker_eval.group_rr(frame, scores, gate_tau=0.8)
    assert rr[0] == 0.5  # gated row 0 first, truth second
    assert rr[1] == 0.5
    assert ranker_eval.group_rr(frame, scores, gate_tau=0.8, k=1)[0] == 0.0


def test_molecule_rr_counts_missing_groups_as_zero():
    groups = pd.DataFrame({"group": [0, 1, 2], "molecule": ["a", "a", "b"], "truth_in_candidates": [True, False, True]})
    out = ranker_eval.molecule_rr(groups, pd.Series({0: 1.0, 2: 0.5}))
    assert out["a"] == 0.5 and out["b"] == 0.5


def test_cross_validate_beats_a_noise_formula():
    frame = synthetic(n_groups=200)
    groups = _groups(frame)
    folds = ranker_eval.assign_folds(groups["molecule"])
    oof, iters = ranker_eval.cross_validate(frame, groups, folds, gate_tau=0.8)
    assert set(oof.index) == set(folds) and len(iters) == 5
    formula = ranker_eval.molecule_rr(groups, ranker_eval.group_rr(frame, frame["formula_score"].to_numpy(), 0.8))
    assert oof.mean() > formula.mean() + 0.3


def test_cross_validate_extra_molecules_train_but_are_not_scored():
    frame = synthetic(n_groups=240)
    groups = _groups(frame)
    clean = groups[groups.molecule.map(lambda m: int(m[1:]) < 100)]
    folds = ranker_eval.assign_folds(clean["molecule"])
    extra = set(groups["molecule"]) - set(folds)
    oof, _ = ranker_eval.cross_validate(frame, clean, folds, extra_molecules=extra, gate_tau=0.8)
    assert set(oof.index) == set(folds)
    half, _ = ranker_eval.cross_validate(frame, clean, folds, fraction=0.5, gate_tau=0.8)
    assert set(half.index) == set(folds)


def test_paired_delta():
    a = pd.Series({"x": 1.0, "y": 0.5, "z": 0.5})
    b = pd.Series({"x": 0.5, "y": 0.5, "z": 0.0})
    out = ranker_eval.paired_delta(a, b)
    assert np.isclose(out["mean"], 1 / 3) and out["n"] == 3 and out["ci_low"] <= out["mean"] <= out["ci_high"]


def test_cross_validate_forwards_monotone_constraints():
    frame = synthetic(n_groups=200)
    groups = _groups(frame)
    folds = ranker_eval.assign_folds(groups["molecule"])
    oof, _ = ranker_eval.cross_validate(frame, groups, folds, gate_tau=0.8, monotone={"lib": 1, "formula_score": 1})
    assert set(oof.index) == set(folds)
    with pytest.raises(ValueError):  # proves the argument reaches ranker.train
        ranker_eval.cross_validate(frame, groups, folds, gate_tau=0.8, monotone={"nope": 1})


def test_cross_validate_by_group_returns_the_oof_rr_of_every_scored_group():
    frame = synthetic(n_groups=200)
    groups = _groups(frame)
    folds = ranker_eval.assign_folds(groups["molecule"])
    by_group, _ = ranker_eval.cross_validate(frame, groups, folds, gate_tau=0.8, by_group=True)
    by_molecule, _ = ranker_eval.cross_validate(frame, groups, folds, gate_tau=0.8)
    assert set(by_group.index) == set(groups["group"])
    assert np.allclose(ranker_eval.molecule_rr(groups, by_group).sort_index(), by_molecule.sort_index())


def test_group_rr_pinned_keeps_library_hit_slots():
    frame = pd.DataFrame({"group": [0, 0, 0], "label": [0, 0, 1], "lib": [0.0, 0.5, 0.0],
                          "mass_error_da": [0.0, 0.0, 0.0], "formula_score": [3.0, 2.0, 1.0]})
    # the model puts the truth (idx 2) first among lib = 0 candidates; idx 1 keeps formula slot 2
    rr = ranker_eval.group_rr(frame, np.array([0.0, 9.0, 5.0]), 0.8, pinned=True)
    assert rr[0] == 1.0
    assert ranker_eval.group_rr(frame, frame["formula_score"].to_numpy(), 0.8, pinned=True)[0] == pytest.approx(1 / 3)


def test_train_accepts_param_overrides():
    from src import ranker
    model = ranker.train(synthetic(seed=1), num_boost_round=5, params={"num_leaves": 7, "seed": 3})
    assert model.params["num_leaves"] == 7 and model.params["seed"] == 3


def test_group_rr_free_ignores_the_gate():
    frame = pd.DataFrame({"group": [0, 0], "label": [0, 1], "lib": [0.9, 0.0], "mass_error_da": [0.0, 0.0]})
    scores = np.array([0.0, 1.0])
    assert ranker_eval.group_rr(frame, scores, gate_tau=0.8)[0] == 0.5
    assert ranker_eval.group_rr(frame, scores, gate_tau=0.8, free=True)[0] == 1.0
