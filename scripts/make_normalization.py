"""Freeze input normalisation constants in configs/normalization.json.

grad_log mean/std are computed over ALL pixels of the TRAIN split (it is a dense input
channel, so every pixel counts, labeled or not). Refuses to overwrite.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cached import CachedKitti
from src.data import REPO_ROOT

PATH = REPO_ROOT / "configs" / "normalization.json"
if PATH.exists():
    sys.exit(f"{PATH} exists: normalisation is frozen.")

ds = CachedKitti("train")
n, s1, s2 = 0, 0.0, 0.0  # running sums in float64 for a stable mean/std
for i in range(len(ds)):
    g = ds[i]["grad_log"].astype(np.float64)
    n, s1, s2 = n + g.size, s1 + g.sum(), s2 + (g ** 2).sum()
mean = s1 / n
std = float(np.sqrt(s2 / n - mean ** 2))

cfg = {
    "disp_scale": 128.0,                  # A: d / 128 (= numDisparities)
    "e_lr_scale": 10.0,                   # C: e_LR / 10 (= cap)
    "rgb_mean": [0.485, 0.456, 0.406],    # B, C: ImageNet stats on [0, 1] RGB
    "rgb_std": [0.229, 0.224, 0.225],
    "grad_log_mean": round(float(mean), 6),
    "grad_log_std": round(std, 6),
    "_note": "grad_log stats from TRAIN split, all pixels. FROZEN.",
}
PATH.write_text(json.dumps(cfg, indent=2) + "\n")
print(json.dumps(cfg, indent=2))
