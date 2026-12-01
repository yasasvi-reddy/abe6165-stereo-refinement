"""Per-scene SGBM features for the CNN: computed once by scripts/build_cache.py,
stored in cache/features/<scene>.npz, loaded with CachedKitti.

Arrays per scene (all H x W):
  disp_filled  float32  SGBM left disparity in px, holes filled (M2 rule)
  disp_right   float32  SGBM right disparity in px, <= 0; failure value = -128.0
  e_lr         float32  left-right inconsistency in [0, 10] (rules in configs/cues.json)
  lr_unknown   bool     True where d_R was invalid (e_lr is 0 there by convention)
  grad         float32  7x7 window gradient, raw
  grad_log     float32  log1p(grad), better-scaled for a network
  filled_mask  bool     True where disp_filled came from hole filling, not from SGBM
"""
import json

import numpy as np

from src.baselines import (dense_prediction, make_sgbm, run_sgbm_left, run_sgbm_right,
                           to_float, valid_left)
from src.cues import load_cues_config, lr_inconsistency, window_gradient
from src.data import REPO_ROOT, KittiStereo

FEATURE_DIR = REPO_ROOT / "cache" / "features"
FEATURE_KEYS = ["disp_filled", "disp_right", "e_lr", "lr_unknown", "grad", "grad_log", "filled_mask"]


def current_params():
    """The frozen configs that the cache depends on."""
    baselines = json.loads((REPO_ROOT / "configs" / "baselines.json").read_text())
    return {"sgbm": baselines["sgbm"], "cues": load_cues_config()}


def compute_features(left_rgb, right_rgb, params):
    sgbm = make_sgbm(params["sgbm"]["block_size"], params["sgbm"]["uniqueness_ratio"])
    left_raw = run_sgbm_left(sgbm, left_rgb, right_rgb)
    right_raw = run_sgbm_right(sgbm, left_rgb, right_rgb)
    disp_filled, _ = dense_prediction(left_raw)
    cues = params["cues"]
    e_lr, lr_unknown = lr_inconsistency(disp_filled, right_raw, cues["e_lr_cap"])
    grad = window_gradient(left_rgb, cues["gradient_window"], cues["gaussian_sigma"])
    return {
        "disp_filled": disp_filled.astype(np.float32),
        "disp_right": to_float(right_raw),
        "e_lr": e_lr.astype(np.float32),
        "lr_unknown": lr_unknown,
        "grad": grad.astype(np.float32),
        "grad_log": np.log1p(grad).astype(np.float32),
        "filled_mask": ~valid_left(left_raw),
    }


class CachedKitti:
    """Like KittiStereo, but each item also contains the cached feature arrays.

    Refuses to load a cache built with different frozen params.
    """

    def __init__(self, split=None):
        self.scenes = KittiStereo(split)
        self.scene_ids = self.scenes.scene_ids
        stamp = FEATURE_DIR / "params.json"
        if not stamp.exists():
            raise FileNotFoundError(f"{stamp} missing: run scripts/build_cache.py")
        if json.loads(stamp.read_text()) != current_params():
            raise RuntimeError("cache/features was built with different params; rebuild it")

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, i):
        sample = self.scenes[i]  # left, right, gt_noc, gt_occ, mask_noc, mask_occ, scene_id
        with np.load(FEATURE_DIR / f"{sample['scene_id']}.npz") as f:
            sample.update({k: f[k] for k in FEATURE_KEYS})
        return sample
