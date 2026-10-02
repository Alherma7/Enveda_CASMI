"""FPNet: spectrum -> fingerprint-bit logits (FPNet spec, Section 2). The
architecture and parameter names are the public 0.339 notebook's, so its
checkpoints load here for the LB reference submission; the training is ours
(src/fpnet_train.py). Ranking a candidate by `f · z` is the Bernoulli
log-likelihood up to a per-query constant.

`version=2` adds the public v2 FPNet's input changes (plan 2026-10-02): intensity as [sqrt(I), I]
through its own embedding, a sinusoidal collision-energy embedding gated by a "known" flag, and the
number of merged spectra; depth (`layers`) and the peak budget (`max_peaks`) are set alongside.
Version 1 checkpoints load and score exactly as before."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.spectra_store import ADDUCT_LIST, INSTR_LIST, MAX_PEAKS, EncodedSpectra


class SinEmb(nn.Module):
    def __init__(self, dim, lo=-2.0, hi=3.2, power=1.0):
        super().__init__()
        n = dim // 2
        wav = torch.pow(10.0, (hi - lo) * torch.pow(torch.linspace(0, 1, n), power) + lo)
        self.register_buffer("inv", (2 * math.pi) / wav)

    def forward(self, x):
        a = x.unsqueeze(-1) * self.inv
        return torch.cat([torch.sin(a), torch.cos(a)], -1)


class Block(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.h = h
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, pad):
        B, N, D = x.shape
        y = self.n1(x)
        q, k, v = self.qkv(y).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=(~pad)[:, None, None, :])
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, N, D)))
        return x + self.drop(self.ff(self.n2(x)))


class FPNet(nn.Module):
    def __init__(self, nbits, d=512, layers=6, heads=8, drop=0.1, version=1, max_peaks=MAX_PEAKS):
        super().__init__()
        if version not in (1, 2):
            raise ValueError(f"unknown FPNet version {version}")
        self.nbits, self.d, self.heads, self.version, self.max_peaks = nbits, d, heads, version, max_peaks
        self.mz_emb = SinEmb(d)
        self.nl_emb = SinEmb(d)
        self.prec_emb = SinEmb(d)
        self.ad = nn.Embedding(len(ADDUCT_LIST), d)
        self.ins = nn.Embedding(len(INSTR_LIST), d)
        if version == 1:
            self.pk = nn.Linear(2 * d + 1, d)
            self.gl = nn.Linear(d + 3, d)
        else:
            self.int_emb = nn.Linear(2, d)
            self.pk = nn.Linear(3 * d, d)
            self.ce_emb = SinEmb(d // 4, lo=0.0, hi=2.2)
            self.gl = nn.Linear(d + d // 4 + 4, d)
        self.blocks = nn.ModuleList([Block(d, heads, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, 2048), nn.GELU(), nn.Dropout(drop), nn.Linear(2048, nbits))

    def forward(self, mz, it, pad, prec, ad, ins, ce, mode, ce_known=None, n_merged=None):
        """`ce_known`, `n_merged` (from `batch_arrays`) are read by version 2 only; `it` is sqrt(I)."""
        B, N = mz.shape
        nl = (prec[:, None] - mz).clamp(min=0)
        if self.version == 1:
            p = self.pk(torch.cat([self.mz_emb(mz), self.nl_emb(nl), it.unsqueeze(-1)], -1))
            g = self.gl(torch.cat([self.prec_emb(prec), (ce / 100.0).unsqueeze(-1), mode.unsqueeze(-1),
                                   torch.log1p(prec).unsqueeze(-1) / 10.0], -1))
        else:
            p = self.pk(torch.cat([self.mz_emb(mz), self.nl_emb(nl), self.int_emb(torch.stack([it, it * it], -1))], -1))
            known = ce_known.float().unsqueeze(-1)
            g = self.gl(torch.cat([self.prec_emb(prec), self.ce_emb(ce / 10.0 + 1.0) * known, known,
                                   (n_merged.float() / 4.0).unsqueeze(-1), mode.unsqueeze(-1),
                                   torch.log1p(prec).unsqueeze(-1) / 10.0], -1))
        g = g + self.ad(ad) + self.ins(ins)
        x = torch.cat([g.unsqueeze(1), p], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], 1)
        for block in self.blocks:
            x = block(x, pad)
        x = self.norm(x)
        mask = (~pad[:, 1:]).float().unsqueeze(-1)
        mean = (x[:, 1:] * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.head(torch.cat([x[:, 0], mean], -1))


def batch_arrays(enc: EncodedSpectra, rows) -> tuple:
    """The model's inputs for `rows` as numpy arrays (mz, it, pad, prec, adduct, instrument, ce, mode,
    ce_known, n_merged); version 1 reads the first eight."""
    rows = np.asarray(rows, dtype=np.int64)
    n = enc.n_peaks[rows].astype(np.int64)
    width = max(int(n.max()) if len(n) else 1, 1)
    return (
        enc.mz[rows, :width].astype(np.float32),
        enc.intensity[rows, :width].astype(np.float32),
        np.arange(width)[None, :] >= n[:, None],
        enc.precursor_mz[rows].astype(np.float32),
        enc.adduct[rows].astype(np.int64),
        enc.instrument[rows].astype(np.int64),
        enc.collision_energy[rows].astype(np.float32),
        enc.polarity[rows].astype(np.float32),
        enc.ce_known[rows].astype(np.float32),
        enc.n_merged[rows].astype(np.float32),
    )


def to_tensors(arrays: tuple, device) -> tuple:
    return tuple(torch.as_tensor(np.ascontiguousarray(x), device=device) for x in arrays)


def batch_inputs(enc: EncodedSpectra, rows, device):
    return to_tensors(batch_arrays(enc, rows), device)


@torch.no_grad()
def predict_logits(model: FPNet, enc: EncodedSpectra, rows=None, batch_size: int = 512) -> np.ndarray:
    device = next(model.parameters()).device
    rows = np.arange(len(enc)) if rows is None else np.asarray(rows, dtype=np.int64)
    out = np.full((len(rows), model.nbits), np.nan, dtype=np.float32)
    usable = np.flatnonzero(enc.n_peaks[rows] > 0)
    model.eval()
    for lo in range(0, len(usable), batch_size):
        part = usable[lo:lo + batch_size]
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            z = model(*batch_inputs(enc, rows[part], device))
        out[part] = z.float().cpu().numpy()
    return out


def average_by_molecule(z: np.ndarray, molecule_ids) -> dict:
    """Mean logits over each molecule's spectra with usable peaks; None when
    none has any (its FPNet term is then 0)."""
    result = {}
    groups = pd.Series(np.arange(len(z))).groupby(np.asarray(molecule_ids, dtype=object), sort=False).groups
    for molecule_id, idx in groups.items():
        block = z[np.asarray(idx)]
        ok = ~np.isnan(block[:, 0])
        result[molecule_id] = block[ok].mean(axis=0) if ok.any() else None
    return result


def molecule_logits(model: FPNet, df: pd.DataFrame, view: str = "single", batch_size: int = 64) -> dict:
    """Logits per `molecule_id`: "single" = each spectrum encoded alone, logits averaged (the
    `fp_single_*` / our models); "merged" = one merged peak list per molecule (`fp_merged_*`,
    trained with merge augmentation). None for a molecule without usable peaks. `batch_size` 64:
    on CPU, 512 kept +1.4 GB of attention buffers resident (64: +0.3 GB, same logits, faster)."""
    from src import spectra_store

    if view == "single":
        return average_by_molecule(predict_logits(model, spectra_store.encode_rows(df, model.max_peaks),
                                                  batch_size=batch_size),
                                   df["molecule_id"].to_numpy(dtype=object))
    if view == "merged" and model.version >= 2:
        # v2 trained on merges within one polarity: one merged input per (molecule, polarity), logits averaged
        sign = np.array([spectra_store.polarity(m, a) > 0 for m, a in zip(
            df["ionization_mode"] if "ionization_mode" in df.columns else [None] * len(df), df["adduct"])])
        codes, uniques = pd.factorize(pd.Series(list(zip(df["molecule_id"], sign))))
        enc, part_ids = spectra_store.encode_merged(df.assign(_part=codes), molecule_col="_part",
                                                    max_peaks=model.max_peaks, merged_ce=True)
        owners = np.array([uniques[int(code)][0] for code in part_ids], dtype=object)
        return average_by_molecule(predict_logits(model, enc, batch_size=batch_size), owners)
    if view == "merged":
        enc, ids = spectra_store.encode_merged(df, max_peaks=model.max_peaks)
        z = predict_logits(model, enc, batch_size=batch_size)
        return {key: (None if np.isnan(row[0]) else row) for key, row in zip(ids, z)}
    raise ValueError(f"unknown FPNet view {view!r}")


def save_checkpoint(path: Path, model: FPNet, bits, extra: dict | None = None, step: int | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {"model": model.state_dict(), "nbits": model.nbits, "d": model.d, "layers": len(model.blocks),
                  "heads": model.heads, "version": model.version, "max_peaks": model.max_peaks,
                  "bits": np.asarray(bits, dtype=np.int64), "extra": extra or {}}
    if step is not None:
        checkpoint["step"] = int(step)
    torch.save(checkpoint, path)


# numpy pieces our older checkpoints pickle their `bits` array with; nothing
# else outside torch's weights-only allowlist is accepted.
_NUMPY_SAFE_GLOBALS = [np._core.multiarray._reconstruct, np.ndarray, np.dtype, np.dtypes.Int64DType]


def load_checkpoint(path: Path, device="cpu"):
    """Our checkpoints and the public notebook's (`model`, `nbits`, `d`,
    `layers`; no `heads` -> 8, no `bits`) both load. Weights-only unpickling:
    a checkpoint carrying arbitrary Python objects (third-party files) is
    rejected instead of executed."""
    with torch.serialization.safe_globals(_NUMPY_SAFE_GLOBALS):
        ck = torch.load(path, map_location="cpu", weights_only=True)
    model = FPNet(ck["nbits"], d=ck["d"], layers=ck["layers"], heads=ck.get("heads", 8),
                  version=ck.get("version", 1), max_peaks=ck.get("max_peaks", MAX_PEAKS))
    model.load_state_dict(ck["model"])
    bits = ck.get("bits")
    return model.to(device).eval(), (None if bits is None else np.asarray(bits, dtype=np.int64))


def check_compatible(model: FPNet, fp_packed: np.ndarray) -> None:
    if fp_packed.shape[1] != (model.nbits + 7) // 8:
        raise ValueError(f"model predicts {model.nbits} bits but the pool fingerprints have {fp_packed.shape[1]} bytes")
