import numpy as np
import pytest
import pandas as pd
import torch

from src import fpnet, fpnet_train
from src import pool as pool_mod
from src import spectra_store as ss


def _toy(tmp_path):
    """Three structures, each with its own peak pattern, 30 spectra each."""
    rng = np.random.default_rng(0)
    patterns = {"A": [50.0, 70.0], "B": [60.0, 90.0], "C": [55.0, 95.0]}
    rows = []
    for key, peaks in patterns.items():
        for _ in range(30):
            rows.append({"inchikey14": key, "ingest_lib": "riken", "precursor_mz": 101.0, "adduct": "[M+H]+",
                         "ms2_mzs": list(np.array(peaks) + rng.normal(0, 0.001, 2)), "ms2_normalized_intensities": [1.0, 0.5]})
    frame = pd.DataFrame(rows)
    enc = ss.encode_rows(frame)
    dense = np.zeros((3, 16), np.uint8)
    dense[0, [0, 1, 2]] = 1
    dense[1, [5, 6, 7]] = 1
    dense[2, [10, 11, 12]] = 1
    pool_frame = pd.DataFrame({"inchikey14": ["A", "B", "C"], "smiles": ["a", "b", "c"],
                               "neutral_mass": [100.0, 100.0002, 100.0004], "source": ["train"] * 3})
    pool_mod.save_pool(pool_frame, np.zeros((3, 256), np.uint8), tmp_path)
    pool = pool_mod.load_pool(tmp_path)
    assert [pool.row_of[k] for k in ["A", "B", "C"]] == [0, 1, 2]  # saved sorted by mass
    fp_packed = np.packbits(dense, axis=1)
    return frame[["inchikey14", "ingest_lib"]], enc, pool, fp_packed


def test_training_rows_filters_keys_libraries_and_empty_spectra():
    rows_frame = pd.DataFrame({"inchikey14": ["A", "B", "C", "A"], "ingest_lib": ["riken", "enveda-180", "riken", "riken"]})
    n_peaks = np.array([3, 3, 3, 0])
    rows, targets = fpnet_train.training_rows(rows_frame, n_peaks, {"A", "B"}, {"A": 7, "B": 8}, exclude_libs=("enveda-180",))
    assert rows.tolist() == [0] and targets.tolist() == [7]


def test_training_rows_take_simulated_spectra_only_for_the_listed_structures():
    # A = training molecule, E = evaluation molecule (not in `keys`), C = another molecule with a simulated spectrum
    rows_frame = pd.DataFrame({"inchikey14": ["A", "A", "E", "E", "C"], "ingest_lib": ["riken", "iceberg", "riken", "iceberg", "iceberg"]})
    n_peaks = np.full(5, 3)
    targets = {"A": 1, "E": 2, "C": 3}
    rows, got = fpnet_train.training_rows(rows_frame, n_peaks, {"A"}, targets, sim_keys={"A", "E"}, sim_libs=("iceberg",))
    assert rows.tolist() == [0, 1, 3] and got.tolist() == [1, 1, 2]  # E's real spectrum and C's simulated one stay out
    rows, _ = fpnet_train.training_rows(rows_frame, n_peaks, {"A"}, targets, sim_libs=("iceberg",))
    assert rows.tolist() == [0]  # a simulated library without a list contributes nothing, even for training molecules


def test_validation_rows_never_query_with_simulated_spectra():
    rows_frame = pd.DataFrame({"inchikey14": ["A", "A", "B"], "ingest_lib": ["riken", "iceberg", "iceberg"]})
    rows, ids = fpnet_train.validation_rows(rows_frame, np.ones(3, np.uint8), {"A", "B"}, exclude_libs=("iceberg",))
    assert rows.tolist() == [0] and ids.tolist() == ["A"]


def test_validation_rows_caps_molecules_and_spectra():
    rows_frame = pd.DataFrame({"inchikey14": ["A"] * 5 + ["B"] * 2 + ["C"], "ingest_lib": ["x"] * 8})
    rows, ids = fpnet_train.validation_rows(rows_frame, np.ones(8, np.uint8), {"A", "B"}, max_molecules=10, per_molecule=3)
    assert sorted(set(ids)) == ["A", "B"] and (ids == "A").sum() == 3 and (ids == "B").sum() == 2


def test_learning_rate_warms_up_then_decays():
    assert fpnet_train.learning_rate(0, 100, 10, 1.0) == 0.1
    assert fpnet_train.learning_rate(9, 100, 10, 1.0) == 1.0
    assert fpnet_train.learning_rate(99, 100, 10, 1.0) < 0.01


def test_window_mrr_perfect_logits_score_one(tmp_path):
    _frame, _enc, pool, fp_packed = _toy(tmp_path)
    z = {k: np.where(np.unpackbits(fp_packed[pool.row_of[k]], count=16) > 0, 5.0, -5.0) for k in ["A", "B", "C"]}
    result = fpnet_train.window_mrr(z, pool, fp_packed)
    assert result["window_mrr"] == 1.0 and result["n"] == 3 and 0 < result["random_mrr"] < 1
    assert fpnet_train.window_mrr({"A": None}, pool, fp_packed)["window_mrr"] == 0.0


def test_training_learns_the_toy_problem(tmp_path):
    rows_frame, enc, pool, fp_packed = _toy(tmp_path)
    rows, targets = fpnet_train.training_rows(rows_frame, enc.n_peaks, {"A", "B", "C"}, pool.row_of)
    torch.manual_seed(0)
    model = fpnet.FPNet(16, d=32, layers=2, heads=4)
    cfg = fpnet_train.TrainConfig(epochs=15, batch_size=16, lr=1e-3, warmup_steps=5, log_every=10_000)
    val_rows, val_ids = fpnet_train.validation_rows(rows_frame, enc.n_peaks, {"A", "B", "C"})
    history = fpnet_train.train(model, enc, rows, targets, fp_packed, cfg,
                                validate=fpnet_train.make_validator(enc, val_rows, val_ids, pool, fp_packed),
                                log=lambda _m: None)
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert history[-1]["window_mrr"] == 1.0


def test_budget_total_steps_fits_the_remaining_time():
    # 200 steps took 100 s (0.5 s/step); 1,000 s budget, 5% reserve -> 950 s -> 1,900 steps in total
    assert fpnet_train.budget_total_steps(10_000, 200, 100.0, 1_000.0) == 1_900
    assert fpnet_train.budget_total_steps(1_000, 200, 100.0, 1_000.0) == 1_000  # already fits: unchanged
    assert fpnet_train.budget_total_steps(10_000, 200, 100.0, None) == 10_000   # no budget
    assert fpnet_train.budget_total_steps(10_000, 200, 2_000.0, 1_000.0) == 200  # over budget: stop now


def test_training_with_a_budget_calibrates_and_stops(tmp_path):
    rows_frame, enc, pool, fp_packed = _toy(tmp_path)
    rows, targets = fpnet_train.training_rows(rows_frame, enc.n_peaks, {"A", "B", "C"}, pool.row_of)
    model = fpnet.FPNet(16, d=32, layers=2, heads=4)
    cfg = fpnet_train.TrainConfig(epochs=50, batch_size=16, warmup_steps=2, log_every=10_000,
                                  max_seconds=1e-6, calibration_steps=3)
    history = fpnet_train.train(model, enc, rows, targets, fp_packed, cfg, log=lambda _m: None)
    assert history[-1]["step"] == 3 and history[-1]["budget_steps"] == 3 and len(history) == 1


def test_main_trains_end_to_end_from_explicit_paths(tmp_path):
    rows = []
    for key, peaks in {"A": [50.0, 70.0], "B": [60.0, 90.0], "C": [55.0, 95.0]}.items():
        for _ in range(4):
            rows.append({"inchikey14": key, "ingest_lib": "riken", "precursor_mz": 101.0, "adduct": "[M+H]+",
                         "ms2_mzs": peaks, "ms2_normalized_intensities": [1.0, 0.5]})
    pd.DataFrame(rows).to_parquet(tmp_path / "train.parquet")
    ss.build_store(tmp_path / "train.parquet", tmp_path / "store", log=lambda _m: None)
    pool_frame = pd.DataFrame({"inchikey14": ["A", "B", "C"], "smiles": ["a", "b", "c"],
                               "neutral_mass": [100.0, 100.0002, 100.0004], "source": ["train"] * 3})
    pool_mod.save_pool(pool_frame, np.zeros((3, 256), np.uint8), tmp_path / "pool")
    np.save(tmp_path / "fp.npy", np.packbits(np.eye(3, 16, dtype=np.uint8), axis=1))
    np.save(tmp_path / "bits.npy", np.arange(16))
    from src import fpnet_data
    fpnet_data.save_cohorts(tmp_path / "cohorts.json", {"tuning": ["X"], "report_a": ["Y"], "report_b": ["Z"],
                                                        "train": ["A", "B"], "internal_val": ["C"]})
    history = fpnet_train.main([
        "--out", str(tmp_path / "run"), "--epochs", "1", "--batch-size", "4", "--d", "32", "--layers", "1",
        "--cohorts", str(tmp_path / "cohorts.json"), "--bits", str(tmp_path / "bits.npy"),
        "--pool-dir", str(tmp_path / "pool"), "--fp-path", str(tmp_path / "fp.npy"),
        "--store-dir", str(tmp_path / "store"), "--max-hours", "1",
    ])
    assert len(history) == 1 and history[0]["n"] == 1
    assert (tmp_path / "run" / "best.pt").exists() and (tmp_path / "run" / "history.csv").exists()
    model, bits = fpnet.load_checkpoint(tmp_path / "run" / "best.pt")
    assert model.nbits == 16 and bits.tolist() == list(range(16))


def test_window_negatives_stay_in_window_and_never_return_the_positive():
    mass = np.array([100.0, 100.0001, 100.0002, 300.0])
    rng = np.random.default_rng(0)
    negs = fpnet_train.sample_window_negatives(mass, np.array([0, 3]), k=8, ppm=10.0, rng=rng)
    assert negs.shape == (2, 8)
    assert set(negs[0]) <= {1, 2}                                  # same window, not the positive
    assert ((negs[1] >= 0) & (negs[1] < len(mass))).all()          # lone structure -> random pool rows


def test_contrastive_loss_is_finite_for_large_logits_and_prefers_the_positive():
    nbits = 800
    pos = torch.ones(nbits)
    neg = torch.zeros(nbits)
    z = torch.full((1, nbits), 5.0)
    good = fpnet_train.contrastive_loss(z, torch.stack([pos, neg, neg])[None])
    bad = fpnet_train.contrastive_loss(z, torch.stack([neg, pos, neg])[None])
    assert torch.isfinite(good) and good < bad


def test_unpack_bits_matches_numpy():
    rng = np.random.default_rng(1)
    packed = rng.integers(0, 256, size=(5, 3), dtype=np.uint8)
    got = fpnet_train.unpack_bits(torch.from_numpy(packed), 20).numpy()
    assert got.dtype == np.float32
    assert (got == np.unpackbits(packed, axis=1, count=20)).all()


def test_training_with_window_negatives_still_learns_the_toy_problem(tmp_path):
    rows_frame, enc, pool, fp_packed = _toy(tmp_path)
    rows, targets = fpnet_train.training_rows(rows_frame, enc.n_peaks, {"A", "B", "C"}, pool.row_of)
    torch.manual_seed(0)
    model = fpnet.FPNet(16, d=32, layers=2, heads=4)
    cfg = fpnet_train.TrainConfig(epochs=15, batch_size=16, lr=1e-3, warmup_steps=5, log_every=10_000,
                                  contrastive_k=2)
    val_rows, val_ids = fpnet_train.validation_rows(rows_frame, enc.n_peaks, {"A", "B", "C"})
    history = fpnet_train.train(model, enc, rows, targets, fp_packed, cfg,
                                validate=fpnet_train.make_validator(enc, val_rows, val_ids, pool, fp_packed),
                                log=lambda _m: None, pool_mass=pool.neutral_mass)
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    assert history[-1]["window_mrr"] == 1.0


def test_augment_keeps_at_least_one_peak_and_jitters_within_ppm():
    rng = np.random.default_rng(0)
    mz = np.full((64, 3), 300.0, np.float32)
    it = np.ones((64, 3), np.float32)
    pad = np.zeros((64, 3), bool)
    m2, i2, p2 = fpnet_train.augment(mz, it, pad, rng)
    assert (~p2).any(axis=1).all()
    assert np.abs(m2 / 300.0 - 1).max() < 5e-5 and (i2 > 0).all()
    assert p2.any() and not np.array_equal(i2, it)   # something was dropped and jittered


def test_batch_arrays_and_batch_inputs_agree(tmp_path):
    _frame, enc, _pool, _fp = _toy(tmp_path)
    arrays = fpnet.batch_arrays(enc, [0, 5, 40])
    tensors = fpnet.batch_inputs(enc, [0, 5, 40], "cpu")
    assert len(arrays) == len(tensors) == 10
    for a, t in zip(arrays, tensors):
        assert np.array_equal(a, t.numpy())


def test_training_with_augmentation_still_learns_the_toy_problem(tmp_path):
    rows_frame, enc, pool, fp_packed = _toy(tmp_path)
    rows, targets = fpnet_train.training_rows(rows_frame, enc.n_peaks, {"A", "B", "C"}, pool.row_of)
    torch.manual_seed(0)
    model = fpnet.FPNet(16, d=32, layers=2, heads=4)
    cfg = fpnet_train.TrainConfig(epochs=15, batch_size=16, lr=1e-3, warmup_steps=5, log_every=10_000, augment=True)
    val_rows, val_ids = fpnet_train.validation_rows(rows_frame, enc.n_peaks, {"A", "B", "C"})
    history = fpnet_train.train(model, enc, rows, targets, fp_packed, cfg,
                                validate=fpnet_train.make_validator(enc, val_rows, val_ids, pool, fp_packed),
                                log=lambda _m: None)
    assert history[-1]["window_mrr"] == 1.0


def _two_spectra_per_structure():
    frame = pd.DataFrame({
        "inchikey14": ["A", "A", "B", "B"], "ingest_lib": ["riken"] * 4, "precursor_mz": [301.0] * 4,
        "adduct": ["[M+H]+"] * 4,
        "ms2_mzs": [[50.0], [90.0], [60.0], [120.0]], "ms2_normalized_intensities": [[1.0]] * 4,
    })
    return frame, ss.encode_rows(frame)


def test_merged_batch_fuses_spectra_of_the_same_structure():
    frame, enc = _two_spectra_per_structure()
    rows, targets = np.arange(4), np.array([0, 0, 1, 1])
    groups = fpnet_train.structure_groups(targets)
    rng = np.random.default_rng(0)
    arrays = fpnet_train.merged_batch_arrays(enc, rows, np.array([0, 2]), groups, 1.0, rng)
    assert (~arrays[2]).sum(axis=1).tolist() == [2, 2]              # each input now carries both spectra's peaks
    assert set(np.round(arrays[0][0], 1)) == {50.0, 90.0}
    plain = fpnet_train.merged_batch_arrays(enc, rows, np.array([0, 2]), groups, 0.0, rng)
    assert (~plain[2]).sum(axis=1).tolist() == [1, 1]


def test_training_with_merge_runs(tmp_path):
    rows_frame, enc, pool, fp_packed = _toy(tmp_path)
    rows, targets = fpnet_train.training_rows(rows_frame, enc.n_peaks, {"A", "B", "C"}, pool.row_of)
    model = fpnet.FPNet(16, d=32, layers=1, heads=4)
    cfg = fpnet_train.TrainConfig(epochs=1, batch_size=16, warmup_steps=2, log_every=10_000, merge_p=0.6)
    history = fpnet_train.train(model, enc, rows, targets, fp_packed, cfg, log=lambda _m: None)
    assert np.isfinite(history[-1]["train_loss"])


def test_learning_rate_can_decay_to_a_floor():
    assert abs(fpnet_train.learning_rate(99, 100, 10, 1.0, floor=0.02) - 0.02) < 1e-3
    assert fpnet_train.learning_rate(9, 100, 10, 1.0, floor=0.02) == 1.0


def test_validation_rows_can_drop_molecules_measured_only_by_one_library():
    rows_frame = pd.DataFrame({"inchikey14": ["A", "A", "B", "B"],
                               "ingest_lib": ["enveda-180", "enveda-180", "enveda-180", "riken"]})
    rows, ids = fpnet_train.validation_rows(rows_frame, np.ones(4, np.uint8), {"A", "B"},
                                            exclude_only_libs=("enveda-180",))
    assert set(ids) == {"B"} and len(rows) == 2


def test_validator_reports_hard_negative_top1(tmp_path):
    rows_frame, enc, pool, fp_packed = _toy(tmp_path)
    val_rows, val_ids = fpnet_train.validation_rows(rows_frame, enc.n_peaks, {"A", "B", "C"})
    validate = fpnet_train.make_validator(enc, val_rows, val_ids, pool, fp_packed, k=4)
    record = validate(fpnet.FPNet(16, d=16, layers=1, heads=2))
    assert 0.0 <= record["hardneg_top1"] <= 1.0
    merged = fpnet_train.make_validator(enc, val_rows, val_ids, pool, fp_packed, k=4, view="merged")
    assert 0.0 <= merged(fpnet.FPNet(16, d=16, layers=1, heads=2))["hardneg_top1"] <= 1.0


def test_hard_negative_top1_is_one_for_perfect_logits(tmp_path):
    _frame, _enc, pool, fp_packed = _toy(tmp_path)
    z = {k: np.where(np.unpackbits(fp_packed[pool.row_of[k]], count=16) > 0, 5.0, -5.0) for k in ["A", "B", "C"]}
    decoys = fpnet_train.fixed_decoys(z.keys(), pool, k=4, ppm=10.0, seed=0)
    assert fpnet_train.hard_negative_top1(z, decoys, pool, fp_packed) == 1.0


def test_training_validates_every_n_steps(tmp_path):
    rows_frame, enc, pool, fp_packed = _toy(tmp_path)
    rows, targets = fpnet_train.training_rows(rows_frame, enc.n_peaks, {"A", "B", "C"}, pool.row_of)
    model = fpnet.FPNet(16, d=16, layers=1, heads=2)
    cfg = fpnet_train.TrainConfig(epochs=2, batch_size=16, warmup_steps=2, log_every=10_000, val_every=4)
    val_rows, val_ids = fpnet_train.validation_rows(rows_frame, enc.n_peaks, {"A", "B", "C"})
    checks = []
    history = fpnet_train.train(model, enc, rows, targets, fp_packed, cfg,
                                validate=fpnet_train.make_validator(enc, val_rows, val_ids, pool, fp_packed, k=2),
                                on_epoch_end=lambda _m, r: checks.append(r["step"]), log=lambda _m: None)
    assert checks == [4, 8, 12] and [h["step"] for h in history] == [4, 8, 12]   # 90 rows / 16 = 6 steps x 2 epochs


def test_load_checkpoint_accepts_extra_optimizer_state_and_step(tmp_path):
    model = fpnet.FPNet(16, d=16, layers=1, heads=2)
    opt = torch.optim.AdamW(model.parameters())
    model(*fpnet.batch_inputs(ss.encode_rows(pd.DataFrame({"precursor_mz": [101.0], "adduct": ["[M+H]+"],
          "ms2_mzs": [[50.0]], "ms2_normalized_intensities": [[1.0]]})), [0], "cpu")).sum().backward()
    opt.step()
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": 20000, "nbits": 16, "d": 16,
                "layers": 1, "heads": 2}, tmp_path / "ck.pt")
    loaded, bits = fpnet.load_checkpoint(tmp_path / "ck.pt")
    assert loaded.nbits == 16 and bits is None


def test_main_trains_with_the_public_recipe_flags(tmp_path):
    rows = []
    for key, peaks in {"A": [50.0, 70.0], "B": [60.0, 90.0], "C": [55.0, 95.0]}.items():
        for _ in range(4):
            rows.append({"inchikey14": key, "ingest_lib": "riken", "precursor_mz": 101.0, "adduct": "[M+H]+",
                         "ms2_mzs": peaks, "ms2_normalized_intensities": [1.0, 0.5]})
    pd.DataFrame(rows).to_parquet(tmp_path / "train.parquet")
    ss.build_store(tmp_path / "train.parquet", tmp_path / "store", log=lambda _m: None)
    pool_frame = pd.DataFrame({"inchikey14": ["A", "B", "C"], "smiles": ["a", "b", "c"],
                               "neutral_mass": [100.0, 100.0002, 100.0004], "source": ["train"] * 3})
    pool_mod.save_pool(pool_frame, np.zeros((3, 256), np.uint8), tmp_path / "pool")
    np.save(tmp_path / "fp.npy", np.packbits(np.eye(3, 16, dtype=np.uint8), axis=1))
    np.save(tmp_path / "bits.npy", np.arange(16))
    from src import fpnet_data
    fpnet_data.save_cohorts(tmp_path / "cohorts.json", {"tuning": ["X"], "report_a": ["Y"], "report_b": ["Z"],
                                                        "train": ["A", "B"], "internal_val": ["C"]})
    history = fpnet_train.main([
        "--out", str(tmp_path / "run"), "--epochs", "2", "--batch-size", "4", "--d", "32", "--layers", "1",
        "--cohorts", str(tmp_path / "cohorts.json"), "--bits", str(tmp_path / "bits.npy"),
        "--pool-dir", str(tmp_path / "pool"), "--fp-path", str(tmp_path / "fp.npy"),
        "--store-dir", str(tmp_path / "store"), "--contrastive-k", "2", "--augment", "--merge-p", "0.6",
        "--val-every", "1", "--lr-floor", "0.02", "--beta2", "0.98", "--val-exclude-only-lib", "enveda-180",
    ])
    assert [h["step"] for h in history] == [1, 2, 3, 4] and "hardneg_top1" in history[0]
    ck = torch.load(tmp_path / "run" / "best.pt", weights_only=False)
    assert ck["step"] in {1, 2, 3, 4} and ck["extra"]["config"]["merge_p"] == 0.6


def test_main_seed_changes_training_but_not_validation(tmp_path):
    rows = []
    for key, peaks in {"A": [50.0, 70.0], "B": [60.0, 90.0], "C": [55.0, 95.0]}.items():
        for _ in range(4):
            rows.append({"inchikey14": key, "ingest_lib": "riken", "precursor_mz": 101.0, "adduct": "[M+H]+",
                         "ms2_mzs": peaks, "ms2_normalized_intensities": [1.0, 0.5]})
    pd.DataFrame(rows).to_parquet(tmp_path / "train.parquet")
    ss.build_store(tmp_path / "train.parquet", tmp_path / "store", log=lambda _m: None)
    pool_frame = pd.DataFrame({"inchikey14": ["A", "B", "C"], "smiles": ["a", "b", "c"],
                               "neutral_mass": [100.0, 100.0002, 100.0004], "source": ["train"] * 3})
    pool_mod.save_pool(pool_frame, np.zeros((3, 256), np.uint8), tmp_path / "pool")
    np.save(tmp_path / "fp.npy", np.packbits(np.eye(3, 16, dtype=np.uint8), axis=1))
    np.save(tmp_path / "bits.npy", np.arange(16))
    from src import fpnet_data
    fpnet_data.save_cohorts(tmp_path / "cohorts.json", {"tuning": ["X"], "report_a": ["Y"], "report_b": ["Z"],
                                                        "train": ["A", "B"], "internal_val": ["C"]})

    def run(seed, out):
        fpnet_train.main([
            "--out", str(tmp_path / out), "--epochs", "1", "--batch-size", "4", "--d", "32", "--layers", "1",
            "--cohorts", str(tmp_path / "cohorts.json"), "--bits", str(tmp_path / "bits.npy"),
            "--pool-dir", str(tmp_path / "pool"), "--fp-path", str(tmp_path / "fp.npy"),
            "--store-dir", str(tmp_path / "store"), "--max-hours", "1", "--seed", str(seed),
        ])
        model, _bits = fpnet.load_checkpoint(tmp_path / out / "last.pt")
        return next(model.parameters()).detach().numpy().copy()

    a, a_again, b = run(1, "a"), run(1, "a2"), run(2, "b")
    assert np.allclose(a, a_again) and not np.allclose(a, b)


def test_main_extra_keys_add_training_spectra_and_are_leak_checked(tmp_path, capsys):
    import json
    rows = []
    for key, peaks in {"A": [50.0, 70.0], "B": [60.0, 90.0], "C": [55.0, 95.0], "D": [52.0, 80.0]}.items():
        for _ in range(4):
            rows.append({"inchikey14": key, "ingest_lib": "riken", "precursor_mz": 101.0, "adduct": "[M+H]+",
                         "ms2_mzs": peaks, "ms2_normalized_intensities": [1.0, 0.5]})
    pd.DataFrame(rows).to_parquet(tmp_path / "train.parquet")
    ss.build_store(tmp_path / "train.parquet", tmp_path / "store", log=lambda _m: None)
    pool_frame = pd.DataFrame({"inchikey14": ["A", "B", "C", "D"], "smiles": ["a", "b", "c", "d"],
                               "neutral_mass": [100.0, 100.0002, 100.0004, 100.0006], "source": ["train"] * 4})
    pool_mod.save_pool(pool_frame, np.zeros((4, 256), np.uint8), tmp_path / "pool")
    np.save(tmp_path / "fp.npy", np.packbits(np.eye(4, 16, dtype=np.uint8), axis=1))
    np.save(tmp_path / "bits.npy", np.arange(16))
    from src import fpnet_data
    fpnet_data.save_cohorts(tmp_path / "cohorts.json", {"tuning": ["X"], "report_a": ["Y"], "report_b": ["Z"],
                                                        "train": ["A", "B"], "internal_val": ["C"]})
    base = ["--epochs", "1", "--batch-size", "4", "--d", "32", "--layers", "1",
            "--cohorts", str(tmp_path / "cohorts.json"), "--bits", str(tmp_path / "bits.npy"),
            "--pool-dir", str(tmp_path / "pool"), "--fp-path", str(tmp_path / "fp.npy"),
            "--store-dir", str(tmp_path / "store"), "--max-hours", "1"]
    (tmp_path / "extra.json").write_text(json.dumps(["D"]))
    import re

    def n_train(args):
        capsys.readouterr()
        fpnet_train.main(args)
        return int(re.search(r"training spectra ([\d,]+)", capsys.readouterr().out).group(1).replace(",", ""))

    plain = n_train(["--out", str(tmp_path / "p"), *base])
    extra = n_train(["--out", str(tmp_path / "e"), *base, "--extra-keys", str(tmp_path / "extra.json")])
    assert (plain, extra) == (8, 12)  # A, B x 4 spectra; + D x 4
    (tmp_path / "leak.json").write_text(json.dumps(["Y"]))  # an evaluation structure (report_a)
    with pytest.raises(AssertionError):
        fpnet_train.main(["--out", str(tmp_path / "l"), *base, "--extra-keys", str(tmp_path / "leak.json")])


def test_main_sim_keys_train_on_an_evaluation_molecule_through_its_simulated_spectra_only(tmp_path, capsys):
    import json
    import re
    rows = []
    for key, peaks in {"A": [50.0, 70.0], "B": [60.0, 90.0], "C": [55.0, 95.0], "Y": [52.0, 80.0]}.items():
        for lib, n in (("riken", 4), ("iceberg", 2)):  # Y = report_a: 4 real spectra (must stay out) + 2 simulated
            rows += [{"inchikey14": key, "ingest_lib": lib, "precursor_mz": 101.0, "adduct": "[M+H]+",
                      "ms2_mzs": peaks, "ms2_normalized_intensities": [1.0, 0.5]}] * n
    pd.DataFrame(rows).to_parquet(tmp_path / "train.parquet")
    ss.build_store(tmp_path / "train.parquet", tmp_path / "store", log=lambda _m: None)
    pool_frame = pd.DataFrame({"inchikey14": ["A", "B", "C", "Y"], "smiles": ["a", "b", "c", "y"],
                               "neutral_mass": [100.0, 100.0002, 100.0004, 100.0006], "source": ["train"] * 4})
    pool_mod.save_pool(pool_frame, np.zeros((4, 256), np.uint8), tmp_path / "pool")
    np.save(tmp_path / "fp.npy", np.packbits(np.eye(4, 16, dtype=np.uint8), axis=1))
    np.save(tmp_path / "bits.npy", np.arange(16))
    from src import fpnet_data
    fpnet_data.save_cohorts(tmp_path / "cohorts.json", {"tuning": ["X"], "report_a": ["Y"], "report_b": ["Z"],
                                                        "train": ["A", "B"], "internal_val": ["C"]})
    base = ["--out", str(tmp_path / "run"), "--epochs", "1", "--batch-size", "4", "--d", "32", "--layers", "1",
            "--cohorts", str(tmp_path / "cohorts.json"), "--bits", str(tmp_path / "bits.npy"),
            "--pool-dir", str(tmp_path / "pool"), "--fp-path", str(tmp_path / "fp.npy"),
            "--store-dir", str(tmp_path / "store"), "--max-hours", "1"]
    (tmp_path / "sim.json").write_text(json.dumps(["A", "Y"]))
    fpnet_train.main([*base, "--sim-keys", str(tmp_path / "sim.json"), "--sim-lib", "iceberg"])
    out = capsys.readouterr().out
    # A, B x 4 real + A, Y x 2 simulated; validation = C's 3 of 4 real spectra, never its simulated ones
    assert re.search(r"training spectra 12; validation spectra 3 ", out)
    assert "simulated training spectra 4 of 12" in out and "'report_a': 1" in out
    with pytest.raises(ValueError):
        fpnet_train.main([*base, "--sim-lib", "iceberg"])


def test_merged_batch_marks_merged_inputs_for_v2():
    frame, enc = _two_spectra_per_structure()
    rows, targets = np.arange(4), np.array([0, 0, 1, 1])
    groups = fpnet_train.structure_groups(targets)
    merged = fpnet_train.merged_batch_arrays(enc, rows, np.array([0, 2]), groups, 1.0, np.random.default_rng(0))
    assert merged[9].tolist() == [2, 2] and merged[8].tolist() == [0.0, 0.0]
    plain = fpnet_train.merged_batch_arrays(enc, rows, np.array([0, 2]), groups, 0.0, np.random.default_rng(0))
    assert plain[9].tolist() == [1, 1]


def test_main_trains_a_v2_model_on_a_160_peak_store(tmp_path):
    rows = []
    for key, peaks in {"A": [50.0, 70.0], "B": [60.0, 90.0], "C": [55.0, 95.0]}.items():
        for _ in range(4):
            rows.append({"inchikey14": key, "ingest_lib": "riken", "precursor_mz": 101.0, "adduct": "[M+H]+",
                         "ms2_mzs": peaks, "ms2_normalized_intensities": [1.0, 0.5], "collision_energy_ev": 20.0})
    pd.DataFrame(rows).to_parquet(tmp_path / "train.parquet")
    ss.build_store(tmp_path / "train.parquet", tmp_path / "store", log=lambda _m: None, max_peaks=160)
    pool_frame = pd.DataFrame({"inchikey14": ["A", "B", "C"], "smiles": ["a", "b", "c"],
                               "neutral_mass": [100.0, 100.0002, 100.0004], "source": ["train"] * 3})
    pool_mod.save_pool(pool_frame, np.zeros((3, 256), np.uint8), tmp_path / "pool")
    np.save(tmp_path / "fp.npy", np.packbits(np.eye(3, 16, dtype=np.uint8), axis=1))
    np.save(tmp_path / "bits.npy", np.arange(16))
    from src import fpnet_data
    fpnet_data.save_cohorts(tmp_path / "cohorts.json", {"tuning": ["X"], "report_a": ["Y"], "report_b": ["Z"],
                                                        "train": ["A", "B"], "internal_val": ["C"]})
    fpnet_train.main([
        "--out", str(tmp_path / "run"), "--epochs", "1", "--batch-size", "4", "--d", "32", "--layers", "2",
        "--cohorts", str(tmp_path / "cohorts.json"), "--bits", str(tmp_path / "bits.npy"),
        "--pool-dir", str(tmp_path / "pool"), "--fp-path", str(tmp_path / "fp.npy"),
        "--store-dir", str(tmp_path / "store"), "--contrastive-k", "2", "--augment", "--merge-p", "0.6",
        "--val-every", "1", "--version", "2",
    ])
    model, _bits = fpnet.load_checkpoint(tmp_path / "run" / "best.pt")
    assert model.version == 2 and model.max_peaks == 160 and len(model.blocks) == 2


def _two_polarities():
    frame = pd.DataFrame({
        "inchikey14": ["A"] * 4, "ingest_lib": ["riken"] * 4, "precursor_mz": [301.0] * 4,
        "adduct": ["[M+H]+", "[M+H]+", "[M-H]-", "[M-H]-"],
        "ms2_mzs": [[50.0], [90.0], [60.0], [120.0]], "ms2_normalized_intensities": [[1.0]] * 4,
        "collision_energy_ev": [20.0, 40.0, None, None],
    })
    return frame, ss.encode_rows(frame)


def test_merge_groups_split_structures_by_polarity():
    _frame, enc = _two_polarities()
    rows, targets = np.arange(4), np.zeros(4, np.int64)
    groups = fpnet_train.structure_groups(fpnet_train.merge_keys(enc, rows, targets))
    rng = np.random.default_rng(0)
    for _ in range(5):
        arrays = fpnet_train.merged_batch_arrays(enc, rows, np.array([0, 2]), groups, 1.0, rng)
        assert set(np.round(arrays[0][0][~arrays[2][0]], 1)) == {50.0, 90.0}    # positive with positive
        assert set(np.round(arrays[0][1][~arrays[2][1]], 1)) == {60.0, 120.0}   # negative with negative


def test_merged_inputs_carry_the_mean_known_energy():
    _frame, enc = _two_polarities()
    rows, targets = np.arange(4), np.zeros(4, np.int64)
    groups = fpnet_train.structure_groups(fpnet_train.merge_keys(enc, rows, targets))
    arrays = fpnet_train.merged_batch_arrays(enc, rows, np.array([0, 2]), groups, 1.0, np.random.default_rng(0))
    assert arrays[6][0] == 30.0 and arrays[8][0] == 1.0          # positive pair: energies 20 and 40
    assert arrays[8][1] == 0.0                                    # negative pair: none known


def test_encode_merged_v2_energy_is_the_mean_of_known_ones():
    frame = pd.DataFrame({"molecule_id": ["m1", "m1", "m2"], "precursor_mz": [201.0] * 3, "adduct": ["[M+H]+"] * 3,
                          "ms2_mzs": [[50.0], [60.0], [70.0]], "ms2_normalized_intensities": [[1.0]] * 3,
                          "collision_energy_ev": [20.0, 40.0, None]})
    v1, _ids = ss.encode_merged(frame)
    assert v1.collision_energy.tolist() == [ss.DEFAULT_CE] * 2 and (v1.ce_known == 0).all()
    v2, _ids = ss.encode_merged(frame, merged_ce=True)
    assert v2.collision_energy[0] == 30.0 and v2.ce_known.tolist() == [1.0, 0.0]


def test_structure_uniform_half_batch():
    targets = np.array([0] * 98 + [1, 2])          # structure 0 dominates the spectra
    keys = targets * 2 + 1
    rng = np.random.default_rng(0)
    groups = fpnet_train.structure_groups(keys)
    drawn = np.concatenate([fpnet_train.structure_uniform(groups, 50, rng) for _ in range(40)])
    share = np.isin(targets[drawn], [1, 2]).mean()
    assert 0.55 < share < 0.80                      # ~2/3 rare structures, vs 2% by spectrum


def test_ce_dropout_hides_known_energies():
    known = np.ones(10_000, np.float32)
    out = fpnet_train.ce_dropout(known, 0.1, np.random.default_rng(0))
    assert 0.08 < 1 - out.mean() < 0.12 and known.all()


def test_training_with_structure_half_and_ce_dropout_runs(tmp_path):
    rows_frame, enc, pool, fp_packed = _toy(tmp_path)
    rows, targets = fpnet_train.training_rows(rows_frame, enc.n_peaks, {"A", "B", "C"}, pool.row_of)
    model = fpnet.FPNet(16, d=32, layers=1, heads=4, version=2)
    cfg = fpnet_train.TrainConfig(epochs=1, batch_size=16, warmup_steps=2, log_every=10_000, merge_p=0.6,
                                  augment=True, structure_half=True, ce_dropout=0.1)
    history = fpnet_train.train(model, enc, rows, targets, fp_packed, cfg, log=lambda _m: None)
    assert np.isfinite(history[-1]["train_loss"])


def test_main_refuses_a_v2_run_on_a_store_without_v2_fields(tmp_path):
    (tmp_path / "store").mkdir()
    with pytest.raises(ValueError, match="predates the v2 fields"):
        fpnet_train.main(["--out", str(tmp_path / "run"), "--store-dir", str(tmp_path / "store"), "--version", "2",
                          "--cohorts", str(tmp_path / "c.json")])


def test_stop_step_ends_training_early_on_the_unchanged_schedule(tmp_path):
    rows_frame, enc, pool, fp_packed = _toy(tmp_path)
    rows, targets = fpnet_train.training_rows(rows_frame, enc.n_peaks, {"A", "B", "C"}, pool.row_of)

    def run(**kwargs):
        torch.manual_seed(0)
        model = fpnet.FPNet(16, d=16, layers=1, heads=2)
        cfg = fpnet_train.TrainConfig(epochs=2, batch_size=16, warmup_steps=2, log_every=10_000, val_every=4, **kwargs)
        history = fpnet_train.train(model, enc, rows, targets, fp_packed, cfg, log=lambda _m: None)
        return history, next(model.parameters()).detach().numpy().copy()

    full, _weights = run()
    stopped, weights = run(stop_step=6)
    assert [h["step"] for h in full] == [4, 8, 12]                       # 90 rows / 16 = 6 steps x 2 epochs
    assert [h["step"] for h in stopped] == [4, 6]                        # validates at the stop step too
    assert {h["budget_steps"] for h in stopped} == {12}                  # the schedule's horizon is not shortened
    assert stopped[0]["train_loss"] == full[0]["train_loss"]             # same trajectory up to the stop
    assert not np.allclose(weights, run(max_steps=6)[1])                 # --max-steps 6 would decay the rate by step 6
    assert [h["step"] for h in run(stop_step=100)[0]] == [4, 8, 12]      # a stop past the schedule changes nothing


def _full_train_fixture(tmp_path):
    """Four structures: A, B train, C internal validation, D held out in report A."""
    rows = []
    for key, peaks in {"A": [50.0, 70.0], "B": [60.0, 90.0], "C": [55.0, 95.0], "D": [52.0, 80.0]}.items():
        for _ in range(4):
            rows.append({"inchikey14": key, "ingest_lib": "riken", "precursor_mz": 101.0, "adduct": "[M+H]+",
                         "ms2_mzs": peaks, "ms2_normalized_intensities": [1.0, 0.5]})
    pd.DataFrame(rows).to_parquet(tmp_path / "train.parquet")
    ss.build_store(tmp_path / "train.parquet", tmp_path / "store", log=lambda _m: None)
    pool_frame = pd.DataFrame({"inchikey14": ["A", "B", "C", "D"], "smiles": ["a", "b", "c", "d"],
                               "neutral_mass": [100.0, 100.0002, 100.0004, 100.0006], "source": ["train"] * 4})
    pool_mod.save_pool(pool_frame, np.zeros((4, 256), np.uint8), tmp_path / "pool")
    np.save(tmp_path / "fp.npy", np.packbits(np.eye(4, 16, dtype=np.uint8), axis=1))
    np.save(tmp_path / "bits.npy", np.arange(16))
    from src import fpnet_data
    fpnet_data.save_cohorts(tmp_path / "cohorts.json", {"tuning": ["X"], "report_a": ["D"], "report_b": ["Z"],
                                                        "train": ["A", "B"], "internal_val": ["C"]})
    return ["--epochs", "3", "--batch-size", "4", "--d", "32", "--layers", "1",
            "--cohorts", str(tmp_path / "cohorts.json"), "--bits", str(tmp_path / "bits.npy"),
            "--pool-dir", str(tmp_path / "pool"), "--fp-path", str(tmp_path / "fp.npy"),
            "--store-dir", str(tmp_path / "store"), "--contrastive-k", "2", "--val-every", "2"]


def test_main_full_train_uses_every_cohort_and_stops_at_a_fixed_step(tmp_path, capsys):
    base = _full_train_fixture(tmp_path)
    history = fpnet_train.main(["--out", str(tmp_path / "full"), *base, "--full-train", "--stop-step", "5"])
    out = capsys.readouterr().out
    assert "training spectra 16;" in out and "FULL TRAIN" in out      # A, B + C (validation) + D (report A), x 4
    assert [h["step"] for h in history] == [2, 4, 5] and history[-1]["budget_steps"] == 12
    assert "insample_hardneg_top1" in history[0] and "insample_window_mrr" in history[0]
    assert not {"hardneg_top1", "window_mrr", "val_bce"} & set(history[0])   # nothing reads as a held-out metric
    assert not (tmp_path / "full" / "best.pt").exists()                # no selection: only the fixed-step weights
    ck = torch.load(tmp_path / "full" / "last.pt", weights_only=False)
    assert ck["step"] == 5 and ck["extra"]["full_train"] and ck["extra"]["config"]["stop_step"] == 5
    assert ck["bits"].tolist() == list(range(16))                      # the bit selection is the given one, untouched
    assert "insample_window_mrr" in pd.read_csv(tmp_path / "full" / "history.csv").columns


def test_main_without_full_train_still_holds_the_cohorts_out(tmp_path, capsys):
    base = _full_train_fixture(tmp_path)
    history = fpnet_train.main(["--out", str(tmp_path / "held"), *base])
    assert "training spectra 8;" in capsys.readouterr().out            # A, B only
    assert [h["step"] for h in history] == [2, 4, 6] and "hardneg_top1" in history[0]
    assert (tmp_path / "held" / "best.pt").exists()


def test_main_full_train_needs_a_stop_step(tmp_path):
    with pytest.raises(ValueError, match="--stop-step"):
        fpnet_train.main(["--out", str(tmp_path / "run"), "--cohorts", str(tmp_path / "c.json"), "--full-train"])
