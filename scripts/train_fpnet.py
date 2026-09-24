"""Train FPNet on the frozen training keys (the logic is `src.fpnet_train.main`,
shared with the Kaggle training kernels).

Usage (repo root):
  C:\Users\alher\anaconda3\envs\casmi2026\python.exe scripts/train_fpnet.py --out models/fpnet/all --max-steps 300   # speed probe
  ... --out models/fpnet/all --epochs 8
  ... --out models/fpnet/no_enveda180 --epochs 8 --exclude-lib enveda-180
Writes <out>/best.pt (best internal window MRR), <out>/last.pt and <out>/history.csv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import fpnet_train  # noqa: E402

if __name__ == "__main__":
    fpnet_train.main()
