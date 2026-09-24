"""Train FPNet on the frozen training keys (run by the user; hours on the RTX 4060).

Usage (repo root):
  C:\\Users\\alher\\anaconda3\\envs\\casmi2026\\python.exe scripts/train_fpnet.py --out models/fpnet/all --max-steps 300   # speed probe
  ... --out models/fpnet/all --epochs 8
  ... --out models/fpnet/no_enveda180 --epochs 8 --exclude-lib enveda-180
Writes <out>/best.pt (best internal window MRR), <out>/last.pt and <out>/history.csv.
"""
import argparse
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from src import fpnet, fpnet_data, fpnet_train, spectra_store  # noqa: E402
from src import pool as pool_mod  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--exclude-lib", action="append", default=[])
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()

    cohorts = fpnet_data.load_cohorts()
    evaluation = {name: cohorts[name] for name in fpnet_data.EVALUATION_COHORTS}
    fpnet_data.assert_no_leak(set(cohorts["train"]) | set(cohorts["internal_val"]), evaluation)
    enc, rows_frame = spectra_store.open_store()
    pool = pool_mod.load_pool()
    fp_packed = pool_mod.load_fpnet_fingerprints()
    bits = np.load(fpnet_data.FPNET_DIR / "bits.npy")
    rows, targets = fpnet_train.training_rows(rows_frame, enc.n_peaks, set(cohorts["train"]), pool.row_of, args.exclude_lib)
    val_rows, val_ids = fpnet_train.validation_rows(rows_frame, enc.n_peaks, set(cohorts["internal_val"]))
    print(f"training spectra {len(rows):,}; validation spectra {len(val_rows):,} "
          f"({len(set(val_ids)):,} molecules); bits {len(bits):,}", flush=True)

    cfg = fpnet_train.TrainConfig(epochs=args.epochs, max_steps=args.max_steps, batch_size=args.batch_size, lr=args.lr,
                                  log_every=args.log_every)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = fpnet.FPNet(len(bits), d=cfg.d, layers=cfg.layers).to(device)
    fpnet.check_compatible(model, fp_packed)
    best = {"window_mrr": -1.0}
    extra = {"config": asdict(cfg), "exclude_libs": args.exclude_lib}

    def on_epoch_end(net, record):
        fpnet.save_checkpoint(args.out / "last.pt", net, bits, {**extra, **record})
        if record["window_mrr"] > best["window_mrr"]:
            best.update(record)
            fpnet.save_checkpoint(args.out / "best.pt", net, bits, {**extra, **record})

    history = fpnet_train.train(model, enc, rows, targets, fp_packed, cfg,
                                validate=fpnet_train.make_validator(enc, val_rows, val_ids, pool, fp_packed),
                                on_epoch_end=on_epoch_end, log=lambda m: print(m, flush=True))
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(args.out / "history.csv", index=False)
    print(f"best: {best}")


if __name__ == "__main__":
    main()
