import numpy as np
import pandas as pd
import pytest

from src import channel2, ranker, ranker_features

FEATURES = list(ranker_features.FEATURES)


def synthetic(n_groups=200, size=10, seed=0):
    """Groups where the truth has a clearly higher fp_raw; formula_score is pure noise; every other
    feature is constant 0, so a model trained here only ever splits on fp_raw / formula_score and
    behaves predictably on out-of-range inputs (the channel2 fixture)."""
    rng = np.random.default_rng(seed)
    frames = []
    for g in range(n_groups):
        frame = pd.DataFrame(np.zeros((size, len(FEATURES)), dtype=np.float32), columns=FEATURES)
        label = np.zeros(size, dtype=np.int8)
        label[rng.integers(size)] = 1
        frame["fp_raw"] = (rng.normal(0, 1, size) + 10 * label).astype(np.float32)
        frame["formula_score"] = rng.normal(size=size).astype(np.float32)
        frame["label"] = label
        frame["group"] = g
        frame["molecule"] = f"m{g // 2}"
        frame["draw"] = g % 2
        frame["gated"] = False
        frame["mass_error_da"] = rng.uniform(0, 0.003, size)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def test_group_sizes():
    assert ranker.group_sizes(np.array([3, 3, 5, 5, 5, 1])).tolist() == [2, 3, 1]
    with pytest.raises(ValueError):
        ranker.group_sizes(np.array([1, 2, 1]))


def test_trained_ranker_puts_the_truth_first():
    train, test = synthetic(seed=0), synthetic(n_groups=50, seed=1)
    model = ranker.train(train, num_boost_round=50)
    scores = ranker.predict(model, test)
    top1 = [g.loc[g.index[np.argmax(scores[g.index])], "label"] for _, g in test.groupby("group")]
    assert np.mean(top1) > 0.9


def test_early_stopping_sets_best_iteration():
    model = ranker.train(synthetic(seed=0), valid=synthetic(n_groups=40, seed=2), num_boost_round=500,
                         early_stopping_rounds=10)
    assert 0 < model.best_iteration < 500


def test_order_candidates_equals_the_shipped_formula_order():
    rng = np.random.default_rng(3)
    for _ in range(50):
        n = int(rng.integers(1, 30))
        lib = np.where(rng.random(n) < 0.3, rng.uniform(0.5, 1.0, n), 0.0)
        formula = rng.normal(size=n)
        mass_error = rng.choice([0.0, 0.001, 0.002], n)
        shipped = np.where(lib >= 0.8, channel2.GATE_BONUS + lib, formula)
        expected = np.lexsort((mass_error, -shipped))
        assert ranker.order_candidates(formula, lib, 0.8, mass_error).tolist() == expected.tolist()


def test_order_candidates_all_gated_and_single():
    lib = np.array([0.85, 0.95, 0.9])
    assert ranker.order_candidates(np.array([9.0, 0.0, 5.0]), lib, 0.8, np.zeros(3)).tolist() == [1, 2, 0]
    assert ranker.order_candidates(np.array([1.0]), np.array([0.0]), 0.8, np.zeros(1)).tolist() == [0]


def test_save_load_round_trip(tmp_path):
    frame = synthetic(n_groups=60)
    model = ranker.train(frame, num_boost_round=20)
    path = tmp_path / "m" / "ranker.txt"
    ranker.save(model, path)
    loaded = ranker.load(path)
    assert np.allclose(ranker.predict(model, frame), ranker.predict(loaded, frame))


def test_load_rejects_missing_file_and_unknown_features(tmp_path):
    with pytest.raises(FileNotFoundError):
        ranker.load(tmp_path / "missing.txt")
    frame = synthetic(n_groups=60).rename(columns={"n_spectra": "renamed_feature"})
    names = [n if n != "n_spectra" else "renamed_feature" for n in FEATURES]
    model = ranker.train(frame, feature_names=names, num_boost_round=5)
    ranker.save(model, tmp_path / "old.txt")
    with pytest.raises(ValueError):
        ranker.load(tmp_path / "old.txt")


def test_monotone_constraint_forbids_punishing_library_evidence():
    # Class-2-only data teaches "library hit = wrong"; +1 on lib / formula_score must forbid it
    rng = np.random.default_rng(5)
    frame = synthetic(n_groups=200)
    wrong = frame["label"].to_numpy() == 0
    hit = wrong & (rng.random(len(frame)) < 0.3)
    frame.loc[hit, "lib"] = rng.uniform(0.3, 0.79, hit.sum()).astype(np.float32)
    frame["fp_raw"] = rng.normal(size=len(frame)).astype(np.float32)  # no other signal: lib is all the model sees
    free = ranker.train(frame, num_boost_round=50)
    tied = ranker.train(frame, num_boost_round=50, monotone={"lib": 1, "formula_score": 1})
    probe = frame[frame["label"] == 1].copy()
    low, high = probe.copy(), probe.copy()
    low["lib"], high["lib"] = np.float32(0.0), np.float32(0.7)
    assert (ranker.predict(free, high) < ranker.predict(free, low)).mean() > 0.5  # the unconstrained model punishes
    assert (ranker.predict(tied, high) >= ranker.predict(tied, low) - 1e-9).all()


def test_monotone_rejects_unknown_feature():
    with pytest.raises(ValueError):
        ranker.train(synthetic(n_groups=60), num_boost_round=5, monotone={"not_a_feature": 1})


def test_load_accepts_a_model_on_a_subset_of_the_features(tmp_path):
    # the no-lib variant: trained without `lib` / `max_lib`, still loadable and predictable
    frame = synthetic(n_groups=60)
    subset = [n for n in FEATURES if n not in ("lib", "max_lib")]
    model = ranker.train(frame, feature_names=subset, num_boost_round=5)
    ranker.save(model, tmp_path / "nolib.txt")
    loaded = ranker.load(tmp_path / "nolib.txt")
    assert loaded.feature_name() == subset
    assert np.allclose(ranker.predict(loaded, frame), ranker.predict(model, frame))


def test_pinned_ordering_keeps_library_hit_slots():
    formula = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    lib = np.array([0.0, 0.5, 0.0, 0.0, 0.9])        # idx 4 gated, idx 1 pinned
    scores = np.array([0.0, 9.0, 1.0, 2.0, 0.0])     # model prefers 3 > 2 > 0 among lib = 0
    order = ranker.order_candidates_pinned(scores, lib, 0.8, np.zeros(5), formula)
    assert order.tolist() == [4, 3, 1, 2, 0]         # gated first; idx 1 keeps its formula slot


def test_pinned_ordering_with_formula_scores_is_the_formula():
    rng = np.random.default_rng(0)
    formula, lib = rng.normal(size=30), np.where(rng.random(30) < 0.3, rng.random(30), 0.0)
    me = rng.random(30)
    got = ranker.order_candidates_pinned(formula, lib, 0.8, me, formula)
    assert got.tolist() == ranker.order_candidates(formula, lib, 0.8, me).tolist()


def test_pinned_ordering_degenerates_to_formula_without_movers_or_pins():
    formula, me = np.array([3.0, 2.0, 1.0]), np.zeros(3)
    for lib in (np.array([0.3, 0.2, 0.1]), np.zeros(3)):
        scores = np.array([0.0, 0.0, 9.0]) if lib.any() else formula
        assert ranker.order_candidates_pinned(scores, lib, 0.8, me, formula).tolist() == [0, 1, 2]


def test_uses_evidence():
    class M:
        def __init__(self, names):
            self.names = names

        def feature_name(self):
            return self.names
    assert ranker.uses_evidence(M(["lib", "frag_score"])) and not ranker.uses_evidence(M(["lib", "fp_raw"]))


def test_bag_averages_members_and_reports_evidence():
    frame = synthetic(seed=2)
    a, b = ranker.train(frame, num_boost_round=5), ranker.train(frame, num_boost_round=9)
    bag = ranker.Bag([a, b])
    assert np.allclose(ranker.predict(bag, frame), (ranker.predict(a, frame) + ranker.predict(b, frame)) / 2)
    assert bag.feature_name() == a.feature_name() and bag.num_trees() == a.num_trees() + b.num_trees()
    assert not ranker.uses_evidence(bag)


def test_free_ordering_ignores_the_library_gate():
    order = ranker.order_candidates_free(np.array([0.1, 0.9, 0.9]), np.array([0.0, 0.002, 0.001]))
    assert order.tolist() == [2, 1, 0]


def test_uses_libagg():
    from src.ranker_features import FEATURES, LIBAGG_FEATURES

    class Stub:
        def __init__(self, names):
            self.names = names

        def feature_name(self):
            return list(self.names)

    assert ranker.uses_libagg(Stub(FEATURES + LIBAGG_FEATURES))
    assert not ranker.uses_libagg(Stub(FEATURES))


def test_uses_ev2_and_load_accepts_the_ev2_block():
    from src.ranker_features import EV2_FEATURES, FEATURES, LIBAGG_FEATURES

    class Stub:
        def __init__(self, names):
            self.names = names

        def feature_name(self):
            return list(self.names)

    assert ranker.uses_ev2(Stub(FEATURES + LIBAGG_FEATURES + EV2_FEATURES))
    assert not ranker.uses_ev2(Stub(FEATURES + LIBAGG_FEATURES))
    assert set(EV2_FEATURES) <= set(ranker.ALL_FEATURES)  # ranker.load would reject an EV2 model otherwise


def test_train_uses_row_weights():
    frame = synthetic(seed=1)
    frame["w"] = np.where(frame["group"] < 100, 5.0, 1.0)
    a = ranker.train(frame, num_boost_round=20)
    b = ranker.train(frame, num_boost_round=20, weight_col="w")
    assert not np.allclose(ranker.predict(a, frame), ranker.predict(b, frame))
