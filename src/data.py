"""KITTI Stereo 2015 loader (training set, `_10` frames only).

Data location: env var KITTI_ROOT (required), the KITTI Stereo 2015 `training` folder,
e.g. export KITTI_ROOT=/path/to/data_scene_flow/training. It must contain
image_2/, image_3/, disp_noc_0/, disp_occ_0/. The data is never stored in the repo.
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SPLITS_PATH = REPO_ROOT / "splits.json"


def kitti_root():
    root = os.environ.get("KITTI_ROOT")
    if not root:
        raise RuntimeError("Set KITTI_ROOT to the KITTI Stereo 2015 folder "
                           "data_scene_flow/training (see README).")
    return Path(root).expanduser()


def kitti_available():
    """True if KITTI_ROOT is set and looks like the training folder (used to skip tests)."""
    return bool(os.environ.get("KITTI_ROOT")) and (kitti_root() / "image_2").exists()


def list_scene_ids(root=None):
    """All scene ids ('000000'...) that have a left `_10` image."""
    root = Path(root) if root else kitti_root()
    return sorted(p.name[:6] for p in (root / "image_2").glob("*_10.png"))


def load_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # OpenCV loads BGR


def load_disparity(path):
    """Read a KITTI 16-bit disparity PNG -> float32 disparity in px, 0 = no label."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)  # UNCHANGED keeps 16 bits
    if raw is None:
        raise FileNotFoundError(path)
    assert raw.dtype == np.uint16, f"{path}: expected uint16, got {raw.dtype}"
    return raw.astype(np.float32) / 256.0  # 0 stays 0, so unlabeled stays 0


def load_splits():
    with open(SPLITS_PATH) as f:
        return json.load(f)


class KittiStereo:
    """Indexable dataset. `split` is 'train'/'val'/'test' (from splits.json) or None for all 200.

    Each item is a dict:
      left, right       uint8  (H, W, 3) RGB
      gt_noc, gt_occ    float32 (H, W) disparity in px, 0 where unlabeled
      mask_noc, mask_occ bool  (H, W) True where labeled (gt > 0)
      scene_id          str, e.g. '000042'
    """

    def __init__(self, split=None, root=None):
        self.root = Path(root) if root else kitti_root()
        self.scene_ids = load_splits()[split] if split else list_scene_ids(self.root)

    def __len__(self):
        return len(self.scene_ids)

    def __getitem__(self, i):
        sid = self.scene_ids[i]
        name = f"{sid}_10.png"
        gt_noc = load_disparity(self.root / "disp_noc_0" / name)
        gt_occ = load_disparity(self.root / "disp_occ_0" / name)
        return {
            "scene_id": sid,
            "left": load_rgb(self.root / "image_2" / name),
            "right": load_rgb(self.root / "image_3" / name),
            "gt_noc": gt_noc,
            "gt_occ": gt_occ,
            "mask_noc": gt_noc > 0,
            "mask_occ": gt_occ > 0,
        }
