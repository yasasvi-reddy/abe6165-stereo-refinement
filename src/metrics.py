"""Disparity error metrics, always computed over a valid-pixel mask.

KITTI ground truth is sparse: pixels with no LiDAR label must be excluded,
never treated as disparity 0. Every function takes an explicit boolean mask.
"""
import numpy as np


def error_counts(pred, gt, mask):
    """Raw counts over masked pixels, for pooling across scenes like official KITTI.

    Returns (n_pixels, sum_abs_error, n_bad). A pixel is "bad" (D1 outlier) if its
    error is > 3 px AND > 5% of the true disparity.
    """
    pred = np.asarray(pred, dtype=np.float64)
    gt = np.asarray(gt, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if not (pred.shape == gt.shape == mask.shape):
        raise ValueError(f"shape mismatch: pred {pred.shape}, gt {gt.shape}, mask {mask.shape}")
    err = np.abs(pred[mask] - gt[mask])
    bad = (err > 3.0) & (err > 0.05 * gt[mask])
    return int(mask.sum()), float(err.sum()), int(bad.sum())


def epe(pred, gt, mask):
    """End-point error: mean absolute disparity error (px) over masked pixels.

    Returns NaN for an empty mask, so an empty mask can never be mistaken
    for a perfect score of 0.
    """
    n, sum_err, _ = error_counts(pred, gt, mask)
    return sum_err / n if n else float("nan")


def d1(pred, gt, mask):
    """KITTI D1: percent of masked pixels that are outliers (see error_counts).
    Returns NaN for an empty mask."""
    n, _, n_bad = error_counts(pred, gt, mask)
    return 100.0 * n_bad / n if n else float("nan")
