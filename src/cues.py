"""Per-pixel reliability cues for the SGBM disparity.

Settings live in configs/cues.json (frozen; written by scripts/make_cues_config.py).
"""
import json

import cv2
import numpy as np

from src.baselines import RIGHT_INVALID_RAW, to_float
from src.data import REPO_ROOT

CUES_CONFIG_PATH = REPO_ROOT / "configs" / "cues.json"


def load_cues_config():
    return json.loads(CUES_CONFIG_PATH.read_text())


def lr_inconsistency(disp_left, right_raw, cap=10.0):
    """Left-right inconsistency e_LR(x, y) = |d_L(x, y) + d_R(x - d_L(x, y), y)|.

    disp_left: hole-filled left disparity in px (float).
    right_raw: raw int16 right map from createRightMatcher (d_R <= 0, see CLAUDE.md).
    The right pixel is found by nearest-pixel lookup (round x - d_L).

    Returns (e_lr, lr_unknown):
      - normal case: e_lr = measured value clipped to [0, cap].
      - x - d_L outside the image (impossible match): e_lr = cap (genuinely unreliable).
      - d_R is the failure value (right map columns 0 and W-127..W-1, an OpenCV quirk;
        so ~99% of these pixels are in the last 128 columns, the rest match column 0):
        e_lr = 0 and lr_unknown = True, meaning "no evidence either way". The flag lets a
        model tell this apart from a real e_LR of 0.
    """
    H, W = disp_left.shape
    ys, xs = np.mgrid[0:H, 0:W]
    xr = np.rint(xs - disp_left).astype(np.int64)
    in_bounds = (xr >= 0) & (xr < W)
    xr = np.clip(xr, 0, W - 1)  # safe index; out-of-bounds pixels are overwritten below

    right_valid = right_raw[ys, xr] > RIGHT_INVALID_RAW
    lr_unknown = in_bounds & ~right_valid
    measured = in_bounds & right_valid

    e = np.full((H, W), cap, dtype=np.float32)  # default: impossible match -> cap
    e[measured] = np.abs(disp_left[measured] + to_float(right_raw)[ys, xr][measured])
    e[lr_unknown] = 0.0
    return np.clip(e, 0.0, cap), lr_unknown


def window_gradient(left_rgb, window=7, sigma=1.0):
    """Local texture: mean Sobel gradient magnitude over a window x window box.

    Grayscale -> Gaussian blur (sigma) -> Sobel magnitude -> box mean. Units are
    grey levels per pixel times the 3x3 Sobel gain (8), kept raw (no normalisation).
    The 7x7 default matches the frozen SGBM block size: it measures texture over
    roughly the patch SGBM matched.
    """
    gray = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), sigma)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.blur(cv2.magnitude(gx, gy), (window, window))  # normalised box filter = mean
