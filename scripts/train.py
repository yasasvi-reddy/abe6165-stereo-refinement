"""Train one residual U-Net run on MPS.

  python scripts/train.py --variant B --seed 0 [--lr 3e-4] [--tag _lrcheck]

Hyperparameters other than --lr are frozen in configs/training.json.
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # must be set before importing torch

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import REPO_ROOT
from src.train import preload, train

cfg = json.loads((REPO_ROOT / "configs" / "training.json").read_text())
ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True, choices=["A", "B", "C"])
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--lr", type=float, default=cfg.get("lr"), help="defaults to the frozen lr")
ap.add_argument("--tag", default="", help="suffix for output names, e.g. _lr1e-3")
ap.add_argument("--epochs", type=int, default=cfg["epochs"],
                help="override the frozen epoch count (M5b long-budget runs only: 40, tag _long40)")
args = ap.parse_args()
if args.lr is None:
    sys.exit("no frozen lr in configs/training.json yet; pass --lr (LR check only)")

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"device {device}, variant {args.variant}, seed {args.seed}, lr {args.lr}, epochs {args.epochs}, "
      f"cfg {cfg}", flush=True)
train_store, val_store = preload("train"), preload("val")
train(args.variant, args.seed, args.lr, args.epochs, cfg["crops_per_scene"], device,
      train_store, val_store, tag=args.tag, batch_size=cfg["batch_size"],
      log=lambda s: print(s, flush=True))
