"""Freeze cue settings in configs/cues.json, including the low-texture threshold tau.

tau = 20th percentile of the window gradient over labeled (noc) pixels of the VAL
split only. Refuses to overwrite: tau must never be recomputed (and never with test).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cues import CUES_CONFIG_PATH, window_gradient
from src.data import KittiStereo

GRADIENT_WINDOW = 7  # = frozen SGBM block size
GAUSSIAN_SIGMA = 1.0
E_LR_CAP = 10.0
TAU_PERCENTILE = 20

if CUES_CONFIG_PATH.exists():
    sys.exit(f"{CUES_CONFIG_PATH} exists: cue settings are frozen.")

ds = KittiStereo("val")
vals = []
for i in range(len(ds)):
    s = ds[i]
    vals.append(window_gradient(s["left"], GRADIENT_WINDOW, GAUSSIAN_SIGMA)[s["mask_noc"]])
tau = float(np.percentile(np.concatenate(vals), TAU_PERCENTILE))

cfg = {  # documentation keys (e_lr_rules, grad_log, boundary_region) were added to the
       # frozen file by hand in M3; tau and the numeric settings are unchanged
    "e_lr_cap": E_LR_CAP,
    "gradient_window": GRADIENT_WINDOW,
    "gaussian_sigma": GAUSSIAN_SIGMA,
    "tau_low_texture": round(tau, 4),
    "tau_percentile": TAU_PERCENTILE,
    "_note": "tau from val split, noc labeled pixels only. FROZEN.",
}
CUES_CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n")
print(json.dumps(cfg, indent=2))
