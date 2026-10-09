"""FPNet training (FPNet spec, Section 2): binary cross-entropy over the
selected bits, AdamW, warm-up + cosine decay, mixed precision on CUDA. Internal
validation reports BCE and the MRR@25 of the truth among its pool candidates
within ±8.5 ppm ranked by `f · z` alone (plus the random-order MRR of the same
windows as a floor)."""
import json
import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src import config, fpnet, spectra_store
from src import pool as pool_mod


@dataclass
class TrainConfig:
    epochs: int = 8
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 2000
    max_steps: int | None = None
    stop_step: int | None = None
    """Stop after this many steps while the learning-rate schedule keeps its own horizon (`max_steps` or the
    epochs): a full-train run ends where the held-out run's selected checkpoint was taken, on the same schedule."""
    d: int = 512
    layers: int = 6
    version: int = 1
    seed: int = config.RANDOM_STATE
    log_every: int = 500
    max_seconds: float | None = None
    calibration_steps: int = 200
    contrastive_k: int = 0
    """> 0 adds the public recipe's window-contrastive loss: the truth against this many decoys
    drawn from the pool's ±`contrastive_ppm` window (plan 2026-09-26, Task 3.1)."""
    contrastive_lam: float = 1.0
    contrastive_ppm: float = 10.0
    augment: bool = False
    merge_p: float = 0.0
    val_every: int | None = None
    """Validate every this many steps (and at the last step) instead of once per epoch (Task 3.4)."""
    lr_floor: float = 0.0
    """Cosine decay ends at lr_floor x lr (public recipe: 0.02)."""
    beta2: float = 0.999
    structure_half: bool = False
    """Half of each batch drawn uniformly over (structure, polarity) groups, half over spectra (public v2)."""
    ce_dropout: float = 0.0
    """With `augment`, share of inputs whose known collision energy is hidden (`ce_known` = 0; public v2: 0.1)."""
    """Probability that a training input is 2-4 spectra of its structure merged (public `fp_merged_*` recipe)."""
    """Public recipe's input noise on every training batch (Task 3.2): peak dropout, intensity and m/z jitter."""


def training_rows(rows_frame, n_peaks, keys: set, pool_row_of: dict, exclude_libs=(), sim_keys=frozenset(), sim_libs=()):
    """Store rows usable for training on `keys`, and each row's pool row (target). Rows of the simulated libraries
    `sim_libs` follow their own list instead: they are used for the structures in `sim_keys` (whatever cohort those
    belong to) and for no other, so an evaluation molecule can contribute its simulated spectra and never a real one."""
    exclude, simulated = set(exclude_libs), set(sim_libs)
    rows, targets = [], []
    for i, (key, lib) in enumerate(zip(rows_frame["inchikey14"].to_numpy(dtype=object),
                                       rows_frame["ingest_lib"].to_numpy(dtype=object))):
        wanted = key in sim_keys if lib in simulated else key in keys and lib not in exclude
        if wanted and n_peaks[i] > 0:
            target = pool_row_of.get(key)
            if target is not None:
                rows.append(i)
                targets.append(target)
    return np.asarray(rows, dtype=np.int64), np.asarray(targets, dtype=np.int64)


def validation_rows(rows_frame, n_peaks, keys: set, max_molecules: int = 2000, per_molecule: int = 3,
                    seed: int = config.RANDOM_STATE, exclude_only_libs=(), exclude_libs=()):
    """Up to `per_molecule` spectra of up to `max_molecules` molecules; a molecule whose every
    usable spectrum comes from `exclude_only_libs` is dropped (e.g. enveda-180's drug-like
    chemistry, so selection is not dominated by it -- plan 2026-09-26 Task 3.4). Rows from `exclude_libs`
    (simulated spectra) are never validation queries."""
    rng = np.random.default_rng(seed)
    only, never = set(exclude_only_libs), set(exclude_libs)
    by_key, libs_of = {}, {}
    for i, (key, lib) in enumerate(zip(rows_frame["inchikey14"].to_numpy(dtype=object),
                                       rows_frame["ingest_lib"].to_numpy(dtype=object))):
        if key in keys and lib not in never and n_peaks[i] > 0:
            by_key.setdefault(key, []).append(i)
            libs_of.setdefault(key, set()).add(lib)
    if only:
        by_key = {key: idx for key, idx in by_key.items() if not libs_of[key] <= only}
    chosen = sorted(by_key)
    if len(chosen) > max_molecules:
        chosen = sorted(rng.choice(np.array(chosen, dtype=object), size=max_molecules, replace=False).tolist())
    rows, ids = [], []
    for key in chosen:
        picked = rng.choice(by_key[key], size=min(per_molecule, len(by_key[key])), replace=False)
        rows.extend(sorted(picked))
        ids.extend([key] * len(picked))
    return np.asarray(rows, dtype=np.int64), np.asarray(ids, dtype=object)


def sample_window_negatives(neutral_mass, pos_rows, k, ppm, rng):
    """k decoys per positive from the pool's ±ppm window (pool sorted by mass); random rows when the
    window holds only the positive. Public recipe (plan 2026-09-26, Phase 3)."""
    mass = neutral_mass[pos_rows]
    tol = mass * ppm / 1e6
    lo = np.searchsorted(neutral_mass, mass - tol, "left")
    hi = np.searchsorted(neutral_mass, mass + tol, "right")
    out = np.empty((len(pos_rows), k), dtype=np.int64)
    for r, (a, b, p) in enumerate(zip(lo, hi, pos_rows)):
        if b - a <= 1:
            out[r] = rng.integers(0, len(neutral_mass), k)
            continue
        c = rng.integers(a, b, k)
        same = c == p
        c[same] = np.where(c[same] + 1 < b, c[same] + 1, a)
        out[r] = c
    return out


def contrastive_loss(z, cand_fp):
    """Cross-entropy of the positive (column 0) among the candidates, scored by `f · z` in fp32,
    centred per example and scaled by sqrt(nbits) so large logits cannot overflow the softmax."""
    raw = torch.bmm(cand_fp.float(), z.float().unsqueeze(-1)).squeeze(-1)
    scores = (raw - raw.mean(dim=1, keepdim=True)) / math.sqrt(z.shape[1])
    return F.cross_entropy(scores, torch.zeros(len(z), dtype=torch.long, device=z.device))


_SHIFTS = torch.arange(7, -1, -1, dtype=torch.uint8)


def unpack_bits(packed, nbits: int):
    """torch equivalent of `np.unpackbits(..., axis=-1, count=nbits)`, as float32 (runs on the GPU)."""
    bits = (packed.unsqueeze(-1) >> _SHIFTS.to(packed.device)) & 1
    return bits.reshape(*packed.shape[:-1], -1)[..., :nbits].float()


def augment(mz, it, pad, rng):
    """Per-spectrum peak dropout at a rate ~U(0, 0.3), intensity x exp(N(0, 0.25)), m/z x (1 + N(0, 5e-6));
    a spectrum left with no peak gets its first one back. Public recipe constants (plan 2026-09-26)."""
    b, n = mz.shape
    keep = rng.random((b, n)) > rng.uniform(0.0, 0.30, size=(b, 1))
    pad = pad | ~keep
    it = (it * np.exp(rng.normal(0.0, 0.25, size=(b, n)))).astype(np.float32)
    mz = (mz * (1.0 + rng.normal(0.0, 5e-6, size=(b, n)))).astype(np.float32)
    empty = pad.all(axis=1)
    pad[empty, 0] = False
    return mz, it, pad


def merge_keys(enc, rows, target_rows) -> np.ndarray:
    """One key per (structure, polarity): merged inputs never mix positive and negative spectra."""
    return np.asarray(target_rows, dtype=np.int64) * 2 + (np.asarray(enc.polarity[rows]) > 0)


def structure_uniform(groups, n: int, rng) -> np.ndarray:
    """`n` training positions: a uniformly drawn group, then a uniformly drawn member of it."""
    order, lo, hi = groups
    starts = np.unique(lo)
    sizes = hi[order[starts]] - starts
    pick = rng.integers(0, len(starts), n)
    return order[starts[pick] + (rng.random(n) * sizes[pick]).astype(np.int64)]


def ce_dropout(ce_known, p: float, rng) -> np.ndarray:
    return np.where(rng.random(len(ce_known)) < p, 0.0, ce_known).astype(np.float32)


def _mean_known_ce(enc, members) -> tuple[float, float]:
    known = np.asarray(enc.ce_known[members]) > 0
    if not known.any():
        return spectra_store.DEFAULT_CE, 0.0
    return float(np.asarray(enc.collision_energy[members])[known].mean()), 1.0


def structure_groups(target_rows) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(order, lo, hi): the training positions of position i's structure are order[lo[i]:hi[i]]."""
    target_rows = np.asarray(target_rows)
    order = np.argsort(target_rows, kind="stable")
    uniq, first, counts = np.unique(target_rows[order], return_index=True, return_counts=True)
    g = np.searchsorted(uniq, target_rows)
    return order, first[g], first[g] + counts[g]


def merged_batch_arrays(enc, rows, batch, groups, merge_p, rng) -> tuple:
    """`fpnet.batch_arrays` for positions `batch`, where each input is, with probability `merge_p`,
    replaced by 2-4 spectra of its structure (itself included) merged by `merge_peaks` and cut to the
    store's peak budget strongest; metadata stays the row's own (public training recipe), except the v2
    inputs: a merged input has `n_merged` = its spectra and the mean of their known energies (public v2)."""
    from src import spectra_store

    arrays = fpnet.batch_arrays(enc, rows[batch])
    if merge_p <= 0:
        return arrays
    max_peaks = enc.mz.shape[1]
    ce, ce_known, n_merged = arrays[6].copy(), arrays[8].copy(), arrays[9].copy()
    order, lo, hi = groups

    def peaks_of(position):
        j = rows[position]
        return enc.mz[j, :enc.n_peaks[j]], enc.intensity[j, :enc.n_peaks[j]].astype(np.float32)

    peaks = []
    for r, i in enumerate(batch):
        n = hi[i] - lo[i]
        if n <= 1 or rng.random() >= merge_p:
            peaks.append(peaks_of(i))
            continue
        k = int(rng.integers(2, min(spectra_store.MAX_TRAIN_MERGE, n) + 1))
        others = order[lo[i]:hi[i]]
        others = rng.choice(others[others != i], size=k - 1, replace=False)
        mz, it = spectra_store.merge_peaks([peaks_of(i)] + [peaks_of(o) for o in others])
        if len(mz) > max_peaks:
            top = np.sort(np.argsort(-it, kind="stable")[:max_peaks])
            mz, it = mz[top], it[top]
        peaks.append((mz, it))
        ce[r], ce_known[r] = _mean_known_ce(enc, rows[np.concatenate([[i], others])])
        n_merged[r] = k
    width = max(max(len(m) for m, _ in peaks), 1)
    mz = np.zeros((len(batch), width), np.float32)
    it = np.zeros((len(batch), width), np.float32)
    pad = np.ones((len(batch), width), bool)
    for r, (m, t) in enumerate(peaks):
        mz[r, :len(m)], it[r, :len(m)], pad[r, :len(m)] = m, t, False
    return (mz, it, pad, *arrays[3:6], ce, arrays[7], ce_known, n_merged)


def learning_rate(step: int, total: int, warmup: int, base: float, floor: float = 0.0) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


def budget_total_steps(total: int, steps_done: int, elapsed: float, max_seconds: float | None, reserve: float = 0.05) -> int:
    """Total steps that fit `max_seconds` (minus a `reserve` share for
    validation and saving) at the speed measured so far; never more than
    `total`, never fewer than `steps_done`. Used for Kaggle's 12-hour
    sessions, where the GPU's speed is not known in advance."""
    if max_seconds is None or steps_done == 0:
        return total
    affordable = int(max_seconds * (1 - reserve) / (elapsed / steps_done))
    return max(steps_done, min(total, affordable))


def window_mrr(molecule_z: dict, pool, fp_packed, ppm: float = 8.5) -> dict:
    """Ties count in the truth's favour (strict `>`), so this is an upper
    bound under ties; `random_mrr` is the expected MRR of a random order."""
    rr, rand = [], []
    for key, z in molecule_z.items():
        row = pool.row_of.get(key)
        if z is None or row is None:
            rr.append(0.0)
            continue
        cand = pool_mod.window(pool, float(pool.neutral_mass[row]), ppm)
        scores = pool_mod.fp_dot(fp_packed[cand], z)
        rank = 1 + int((scores > scores[np.flatnonzero(cand == row)[0]]).sum())
        rr.append(1.0 / rank if rank <= config.TOPN else 0.0)
        rand.append(sum(1.0 / r for r in range(1, min(len(cand), config.TOPN) + 1)) / len(cand))
    return {"window_mrr": float(np.mean(rr)) if rr else float("nan"),
            "random_mrr": float(np.mean(rand)) if rand else float("nan"), "n": len(rr)}


def fixed_decoys(keys, pool, k: int = 63, ppm: float = 10.0, seed: int = config.RANDOM_STATE) -> dict:
    """Per molecule, `k` window decoys drawn once (seeded), so hard-negative top-1 is comparable
    across validation checks."""
    keys = [key for key in keys if key in pool.row_of]
    rows = np.asarray([pool.row_of[key] for key in keys], dtype=np.int64)
    negs = sample_window_negatives(pool.neutral_mass, rows, k, ppm, np.random.default_rng(seed))
    return {key: np.concatenate([[row], neg]) for key, row, neg in zip(keys, rows, negs)}


def hard_negative_top1(molecule_z: dict, decoys: dict, pool, fp_packed) -> float:
    """Share of molecules whose truth scores strictly above all of its fixed window decoys by
    `f · z` (the public recipe's selection metric); a molecule without logits counts as a miss."""
    hits = []
    for key, cand in decoys.items():
        z = molecule_z.get(key)
        if z is None:
            hits.append(0.0)
            continue
        scores = pool_mod.fp_dot(fp_packed[cand], z)
        hits.append(float(scores[0] > scores[1:].max()))
    return float(np.mean(hits)) if hits else float("nan")


def _merged_encoding(enc, rows, molecule_ids):
    """One input per validation molecule: its validation spectra merged (metadata of the first)."""
    from src import spectra_store

    groups = pd.Series(np.arange(len(rows))).groupby(np.asarray(molecule_ids, dtype=object), sort=False).groups
    keys = list(groups)
    max_peaks = enc.mz.shape[1]
    out = spectra_store._empty(len(keys), max_peaks)
    for i, key in enumerate(keys):
        members = [rows[j] for j in groups[key]]
        mz, it = spectra_store.merge_peaks([(enc.mz[r, :enc.n_peaks[r]], enc.intensity[r, :enc.n_peaks[r]].astype(np.float32))
                                            for r in members])
        if len(mz) > max_peaks:
            top = np.sort(np.argsort(-it, kind="stable")[:max_peaks])
            mz, it = mz[top], it[top]
        first = members[0]
        out.mz[i, :len(mz)], out.intensity[i, :len(mz)], out.n_peaks[i] = mz, it, len(mz)
        for name in ("precursor_mz", "adduct", "instrument", "collision_energy", "polarity"):
            getattr(out, name)[i] = getattr(enc, name)[first]
        out.collision_energy[i], out.ce_known[i] = _mean_known_ce(enc, members)
        out.n_merged[i] = len(members)
    return out, np.asarray(keys, dtype=object)


def make_validator(enc, rows, molecule_ids, pool, fp_packed, k: int = 63, ppm: float = 10.0, view: str = "single"):
    """BCE, window MRR (±8.5 ppm, all pool candidates) and hard-negative top-1 (truth vs `k` fixed
    ±`ppm` decoys). view "merged" feeds each molecule's validation spectra as one merged input."""
    targets = np.asarray([pool.row_of[m] for m in molecule_ids], dtype=np.int64)
    decoys = fixed_decoys(dict.fromkeys(molecule_ids), pool, k, ppm)
    merged = _merged_encoding(enc, rows, molecule_ids) if view == "merged" else None

    def validate(model) -> dict:
        z = fpnet.predict_logits(model, enc, rows)
        ok = ~np.isnan(z[:, 0])
        y = np.unpackbits(np.asarray(fp_packed[targets[ok]]), axis=1, count=model.nbits).astype(np.float32)
        bce = float(F.binary_cross_entropy_with_logits(torch.from_numpy(z[ok]), torch.from_numpy(y)))
        if merged is None:
            molecule_z = fpnet.average_by_molecule(z, molecule_ids)
        else:
            zm = fpnet.predict_logits(model, merged[0])
            molecule_z = {key: (None if np.isnan(row[0]) else row) for key, row in zip(merged[1], zm)}
        return {"val_bce": bce, **window_mrr(molecule_z, pool, fp_packed),
                "hardneg_top1": hard_negative_top1(molecule_z, decoys, pool, fp_packed)}

    return validate


def train(model, enc, rows, target_rows, fp_packed, cfg: TrainConfig, validate=None, on_epoch_end=None, log=print,
          pool_mass=None) -> list:
    """`pool_mass` (the pool's sorted neutral masses) is needed when `cfg.contrastive_k` > 0."""
    device = next(model.parameters()).device
    fp_device = None
    if cfg.contrastive_k:
        if pool_mass is None:
            raise ValueError("contrastive_k > 0 needs pool_mass")
        fp_device = torch.as_tensor(np.array(fp_packed, copy=True), device=device)  # a writable copy of the memmap
        neg_rng = np.random.default_rng(cfg.seed + 1)
    aug_rng = np.random.default_rng(cfg.seed + 2)
    merge_rng = np.random.default_rng(cfg.seed + 3)
    groups = structure_groups(merge_keys(enc, rows, target_rows)) if cfg.merge_p > 0 or cfg.structure_half else None
    sample_rng = np.random.default_rng(cfg.seed + 4)
    use_amp = device.type == "cuda"
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, cfg.beta2))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    total = cfg.max_steps or cfg.epochs * math.ceil(len(rows) / cfg.batch_size)
    end = total if cfg.stop_step is None else min(total, cfg.stop_step)  # last step run; `total` drives the schedule
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    history, step, start = [], 0, time.time()
    for epoch in range(cfg.epochs):
        model.train()
        order = rng.permutation(len(rows))
        losses = []
        for lo in range(0, len(order), cfg.batch_size):
            if step >= end:
                break
            batch = order[lo:lo + cfg.batch_size]
            if cfg.structure_half:
                half = len(batch) // 2
                batch = np.concatenate([batch[:half], structure_uniform(groups, len(batch) - half, sample_rng)])
            batch = np.sort(batch)
            arrays = merged_batch_arrays(enc, rows, batch, groups, cfg.merge_p, merge_rng)
            if cfg.augment:
                arrays = (*augment(*arrays[:3], aug_rng), *arrays[3:])
                if cfg.ce_dropout > 0:
                    arrays = (*arrays[:8], ce_dropout(arrays[8], cfg.ce_dropout, aug_rng), arrays[9])
            inputs = fpnet.to_tensors(arrays, device)
            y = torch.as_tensor(np.unpackbits(np.asarray(fp_packed[target_rows[batch]]), axis=1, count=model.nbits),
                                dtype=torch.float32, device=device)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, total, cfg.warmup_steps, cfg.lr, cfg.lr_floor)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(*inputs)
            loss = F.binary_cross_entropy_with_logits(logits.float(), y)
            if fp_device is not None:
                pos = target_rows[batch]
                negs = sample_window_negatives(pool_mass, pos, cfg.contrastive_k, cfg.contrastive_ppm, neg_rng)
                cand = torch.as_tensor(np.concatenate([pos[:, None], negs], 1), device=device)
                loss = loss + cfg.contrastive_lam * contrastive_loss(logits.float(), unpack_bits(fp_device[cand], model.nbits))
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
            step += 1
            if step == cfg.calibration_steps and cfg.max_seconds is not None:
                total = budget_total_steps(total, step, time.time() - start, cfg.max_seconds)
                end = total if cfg.stop_step is None else min(total, cfg.stop_step)
                log(f"time budget: {total:,} steps fit in {cfg.max_seconds / 3600:.1f} h")
            if step % cfg.log_every == 0:
                log(f"step {step:,}/{total:,} loss {np.mean(losses[-cfg.log_every:]):.4f} "
                    f"{(time.time() - start) / step:.3f} s/step")
            if cfg.val_every and (step % cfg.val_every == 0 or step >= end):
                record = {"epoch": epoch, "step": step, "train_loss": float(np.mean(losses[-cfg.val_every:])),
                          "seconds": round(time.time() - start), "budget_steps": total}
                if validate is not None:
                    record.update(validate(model))
                    model.train()
                history.append(record)
                log(str(record))
                if on_epoch_end is not None:
                    on_epoch_end(model, record)
        if cfg.val_every:
            if step >= end:
                break
            continue
        record = {"epoch": epoch, "step": step, "train_loss": float(np.mean(losses)) if losses else float("nan"),
                  "seconds": round(time.time() - start), "budget_steps": total}
        if validate is not None:
            record.update(validate(model))
        history.append(record)
        log(str(record))
        if on_epoch_end is not None:
            on_epoch_end(model, record)
        if step >= end:
            break
    return history


def main(argv=None) -> list:
    """Train FPNet on the frozen training keys and save `best.pt` (best
    internal window MRR), `last.pt` and `history.csv` under `--out`. Paths
    default to the local project layout; the Kaggle training kernels pass
    their own (FPNet spec Section 2, "Where").

    `--full-train` trains on every cohort of `--cohorts` (evaluation cohorts and internal validation included),
    for a final model once the recipe is fixed. Nothing is held out, so no checkpoint is selected: the run
    stops at `--stop-step` and only `last.pt` (that step) is written. The validation metrics are still
    logged, under an `insample_` prefix, as a training monitor."""
    import argparse
    from dataclasses import asdict
    from pathlib import Path

    import pandas as pd

    from src import fpnet_data, spectra_store

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--d", type=int, default=512)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--version", type=int, default=1, choices=(1, 2),
                        help="FPNet inputs; the peak budget is the store's (build_store max_peaks)")
    parser.add_argument("--exclude-lib", action="append", default=[])
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--max-hours", type=float, default=None)
    parser.add_argument("--cohorts", type=Path, default=fpnet_data.COHORTS_JSON)
    parser.add_argument("--bits", type=Path, default=fpnet_data.FPNET_DIR / "bits.npy")
    parser.add_argument("--pool-dir", type=Path, default=pool_mod.POOL_DIR)
    parser.add_argument("--fp-path", type=Path, default=pool_mod.POOL_DIR / pool_mod.FPNET_FP_FILE)
    parser.add_argument("--store-dir", type=Path, default=spectra_store.STORE_DIR)
    parser.add_argument("--contrastive-k", type=int, default=0)
    parser.add_argument("--contrastive-lam", type=float, default=1.0)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--merge-p", type=float, default=0.0)
    parser.add_argument("--val-every", type=int, default=None)
    parser.add_argument("--lr-floor", type=float, default=0.0)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--structure-half", action="store_true")
    parser.add_argument("--ce-dropout", type=float, default=0.0)
    parser.add_argument("--val-exclude-only-lib", action="append", default=[])
    parser.add_argument("--extra-keys", type=Path, default=None,
                        help="JSON list of extra training structures (e.g. ISDB in-silico spectra); leak-asserted")
    parser.add_argument("--sim-keys", type=Path, default=None,
                        help="JSON list of structures whose SIMULATED spectra (rows of --sim-lib) are training data, "
                             "evaluation molecules included on purpose (simulated-training sheet 2026-10-05, arm T); "
                             "their real spectra stay out unless the structure is a training one")
    parser.add_argument("--sim-lib", action="append", default=[],
                        help="ingest_lib of simulated spectra: used only for --sim-keys, never as validation queries")
    parser.add_argument("--stop-step", type=int, default=None,
                        help="stop after this many steps; the schedule keeps its horizon (--max-steps or epochs)")
    parser.add_argument("--full-train", action="store_true",
                        help="train on every cohort (nothing held out); needs --stop-step, writes only last.pt")
    parser.add_argument("--seed", type=int, default=config.RANDOM_STATE,
                        help="training randomness only (init, batches, negatives, augmentation); the validation set stays fixed")
    args = parser.parse_args(argv)
    if args.full_train and args.stop_step is None:
        raise ValueError("--full-train has no held-out data to select a checkpoint with: give --stop-step")
    if args.version >= 2 and not (Path(args.store_dir) / "ce_known.npy").exists():
        raise ValueError(f"{args.store_dir} predates the v2 fields (ce_known, n_merged): rebuild it with build_store")

    cohorts = fpnet_data.load_cohorts(args.cohorts)
    evaluation = {name: cohorts[name] for name in fpnet_data.EVALUATION_COHORTS}
    train_keys = fpnet_data.all_keys(cohorts) if args.full_train else set(cohorts["train"])
    if args.extra_keys is not None:
        extra = set(json.loads(Path(args.extra_keys).read_text()))
        if not args.full_train:
            fpnet_data.assert_no_leak(extra, {**evaluation, "internal_val": cohorts["internal_val"]})
        train_keys |= extra
    if not args.full_train:
        fpnet_data.assert_no_leak(train_keys | set(cohorts["internal_val"]), evaluation)
    enc, rows_frame = spectra_store.open_store(args.store_dir)
    pool = pool_mod.load_pool(args.pool_dir)
    fp_packed = np.load(args.fp_path, mmap_mode="r")
    bits = np.load(args.bits)
    if (args.sim_keys is None) != (not args.sim_lib):
        raise ValueError("--sim-keys and --sim-lib go together")
    sim_keys = frozenset() if args.sim_keys is None else frozenset(json.loads(Path(args.sim_keys).read_text()))
    rows, targets = training_rows(rows_frame, enc.n_peaks, train_keys, pool.row_of, args.exclude_lib, sim_keys, args.sim_lib)
    val_rows, val_ids = validation_rows(rows_frame, enc.n_peaks, set(cohorts["internal_val"]),
                                        exclude_only_libs=args.val_exclude_only_lib, exclude_libs=args.sim_lib)
    if sim_keys:
        libs = rows_frame["ingest_lib"].to_numpy(dtype=object)[rows]
        n_sim = int(np.isin(libs, args.sim_lib).sum())
        held = {name: len(sim_keys & set(keys)) for name, keys in {**evaluation, "internal_val": cohorts["internal_val"]}.items()}
        print(f"simulated training spectra {n_sim:,} of {len(rows):,} ({n_sim / max(len(rows), 1):.1%}), {len(sim_keys):,} structures; "
              f"held-out structures trained on through simulated spectra only: {held}", flush=True)
    print(f"training spectra {len(rows):,}; validation spectra {len(val_rows):,} "
          f"({len(set(val_ids)):,} molecules); bits {len(bits):,}", flush=True)
    if args.full_train:
        print(f"FULL TRAIN: all {len(cohorts)} cohorts are training data ({len(train_keys):,} structures); the "
              f"validation molecules are trained on, so every insample_* metric is in-sample (a monitor, not an "
              f"estimate); fixed stop at step {args.stop_step:,}, no checkpoint selection", flush=True)

    cfg = TrainConfig(epochs=args.epochs, max_steps=args.max_steps, batch_size=args.batch_size, lr=args.lr,
                      d=args.d, layers=args.layers, version=args.version, log_every=args.log_every,
                      stop_step=args.stop_step,
                      max_seconds=None if args.max_hours is None else args.max_hours * 3600,
                      contrastive_k=args.contrastive_k, contrastive_lam=args.contrastive_lam, augment=args.augment,
                      merge_p=args.merge_p, val_every=args.val_every, lr_floor=args.lr_floor, beta2=args.beta2,
                      structure_half=args.structure_half, ce_dropout=args.ce_dropout,
                      seed=args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)  # the initial weights too, not only training (they were unseeded before --seed)
    model = fpnet.FPNet(len(bits), d=cfg.d, layers=cfg.layers, version=cfg.version, max_peaks=enc.mz.shape[1]).to(device)
    fpnet.check_compatible(model, fp_packed)
    metric = "hardneg_top1" if cfg.val_every else "window_mrr"
    best = {metric: -1.0}
    extra = {"config": asdict(cfg), "exclude_libs": args.exclude_lib, "sim_libs": args.sim_lib, "n_sim_keys": len(sim_keys)}
    validate = make_validator(enc, val_rows, val_ids, pool, fp_packed,
                              view="merged" if cfg.merge_p > 0 else "single")

    def on_epoch_end(net, record):
        fpnet.save_checkpoint(args.out / "last.pt", net, bits, {**extra, **record})
        if record[metric] > best[metric]:
            best.update(record)
            fpnet.save_checkpoint(args.out / "best.pt", net, bits, {**extra, **record}, step=record["step"])

    if args.full_train:
        extra["full_train"] = True
        held_out_validate = validate

        def validate(net):
            return {f"insample_{name}": value for name, value in held_out_validate(net).items()}

        def on_epoch_end(net, record):
            fpnet.save_checkpoint(args.out / "last.pt", net, bits, {**extra, **record}, step=record["step"])

    history = train(model, enc, rows, targets, fp_packed, cfg, validate=validate,
                    on_epoch_end=on_epoch_end, log=lambda m: print(m, flush=True), pool_mass=pool.neutral_mass)
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(args.out / "history.csv", index=False)
    if args.full_train:
        print(f"full train: last.pt is step {history[-1]['step']:,} (fixed stop, not selected)", flush=True)
    else:
        print(f"best: {best}", flush=True)
    return history
