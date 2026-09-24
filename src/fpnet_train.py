"""FPNet training (FPNet spec, Section 2): binary cross-entropy over the
selected bits, AdamW, warm-up + cosine decay, mixed precision on CUDA. Internal
validation reports BCE and the MRR@25 of the truth among its pool candidates
within ±8.5 ppm ranked by `f · z` alone (plus the random-order MRR of the same
windows as a floor)."""
import math
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from src import config, fpnet
from src import pool as pool_mod


@dataclass
class TrainConfig:
    epochs: int = 8
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_steps: int = 2000
    max_steps: int | None = None
    d: int = 512
    layers: int = 6
    seed: int = config.RANDOM_STATE
    log_every: int = 500


def training_rows(rows_frame, n_peaks, keys: set, pool_row_of: dict, exclude_libs=()):
    """Store rows usable for training on `keys`, and each row's pool row (target)."""
    exclude = set(exclude_libs)
    rows, targets = [], []
    for i, (key, lib) in enumerate(zip(rows_frame["inchikey14"].to_numpy(dtype=object),
                                       rows_frame["ingest_lib"].to_numpy(dtype=object))):
        if key in keys and lib not in exclude and n_peaks[i] > 0:
            target = pool_row_of.get(key)
            if target is not None:
                rows.append(i)
                targets.append(target)
    return np.asarray(rows, dtype=np.int64), np.asarray(targets, dtype=np.int64)


def validation_rows(rows_frame, n_peaks, keys: set, max_molecules: int = 2000, per_molecule: int = 3,
                    seed: int = config.RANDOM_STATE):
    rng = np.random.default_rng(seed)
    by_key = {}
    for i, key in enumerate(rows_frame["inchikey14"].to_numpy(dtype=object)):
        if key in keys and n_peaks[i] > 0:
            by_key.setdefault(key, []).append(i)
    chosen = sorted(by_key)
    if len(chosen) > max_molecules:
        chosen = sorted(rng.choice(np.array(chosen, dtype=object), size=max_molecules, replace=False).tolist())
    rows, ids = [], []
    for key in chosen:
        picked = rng.choice(by_key[key], size=min(per_molecule, len(by_key[key])), replace=False)
        rows.extend(sorted(picked))
        ids.extend([key] * len(picked))
    return np.asarray(rows, dtype=np.int64), np.asarray(ids, dtype=object)


def learning_rate(step: int, total: int, warmup: int, base: float) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * 0.5 * (1 + math.cos(math.pi * progress))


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


def make_validator(enc, rows, molecule_ids, pool, fp_packed):
    targets = np.asarray([pool.row_of[m] for m in molecule_ids], dtype=np.int64)

    def validate(model) -> dict:
        z = fpnet.predict_logits(model, enc, rows)
        ok = ~np.isnan(z[:, 0])
        y = np.unpackbits(np.asarray(fp_packed[targets[ok]]), axis=1, count=model.nbits).astype(np.float32)
        bce = float(F.binary_cross_entropy_with_logits(torch.from_numpy(z[ok]), torch.from_numpy(y)))
        return {"val_bce": bce, **window_mrr(fpnet.average_by_molecule(z, molecule_ids), pool, fp_packed)}

    return validate


def train(model, enc, rows, target_rows, fp_packed, cfg: TrainConfig, validate=None, on_epoch_end=None, log=print) -> list:
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    total = cfg.max_steps or cfg.epochs * math.ceil(len(rows) / cfg.batch_size)
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    history, step, start = [], 0, time.time()
    for epoch in range(cfg.epochs):
        model.train()
        order = rng.permutation(len(rows))
        losses = []
        for lo in range(0, len(order), cfg.batch_size):
            if step >= total:
                break
            batch = np.sort(order[lo:lo + cfg.batch_size])
            inputs = fpnet.batch_inputs(enc, rows[batch], device)
            y = torch.as_tensor(np.unpackbits(np.asarray(fp_packed[target_rows[batch]]), axis=1, count=model.nbits),
                                dtype=torch.float32, device=device)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, total, cfg.warmup_steps, cfg.lr)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(*inputs)
            loss = F.binary_cross_entropy_with_logits(logits.float(), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
            step += 1
            if step % cfg.log_every == 0:
                log(f"step {step:,}/{total:,} loss {np.mean(losses[-cfg.log_every:]):.4f} "
                    f"{(time.time() - start) / step:.3f} s/step")
        record = {"epoch": epoch, "step": step, "train_loss": float(np.mean(losses)) if losses else float("nan"),
                  "seconds": round(time.time() - start)}
        if validate is not None:
            record.update(validate(model))
        history.append(record)
        log(str(record))
        if on_epoch_end is not None:
            on_epoch_end(model, record)
        if step >= total:
            break
    return history
