"""Metric tests on synthetic data (no dataset needed)."""
import numpy as np

from src.metrics import d1, epe


def make_sparse_gt(seed=0):
    """Fake sparse GT: disparities in [5, 100], ~30% of pixels labeled."""
    rng = np.random.default_rng(seed)
    gt = rng.uniform(5, 100, size=(50, 80))
    gt[rng.random(gt.shape) > 0.3] = 0.0  # 0 = no label, like KITTI
    return gt, gt > 0


def test_gt_vs_itself_is_perfect():
    gt, mask = make_sparse_gt()
    assert epe(gt, gt, mask) == 0.0
    assert d1(gt, gt, mask) == 0.0


def test_constant_10px_offset():
    gt, mask = make_sparse_gt()
    pred = gt + 10.0
    assert np.isclose(epe(pred, gt, mask), 10.0)
    # 10 px > 3 px, and 10 px > 5% of any gt <= 100 px (5 px) -> all outliers
    assert d1(pred, gt, mask) == 100.0


def test_d1_needs_both_conditions():
    # gt = 100 px, error = 4 px: > 3 px but NOT > 5 px (5% of 100) -> inlier
    gt = np.full((4, 4), 100.0)
    mask = np.ones_like(gt, dtype=bool)
    assert d1(gt + 4.0, gt, mask) == 0.0
    assert d1(gt + 6.0, gt, mask) == 100.0


def test_invalid_pixels_are_ignored():
    gt, mask = make_sparse_gt()
    pred = gt + 2.0
    pred_garbage = pred.copy()
    pred_garbage[~mask] = 1e6  # wild values where there is no label
    assert epe(pred, gt, mask) == epe(pred_garbage, gt, mask)
    assert d1(pred, gt, mask) == d1(pred_garbage, gt, mask)


def test_empty_mask_returns_nan():
    gt, _ = make_sparse_gt()
    empty = np.zeros_like(gt, dtype=bool)
    assert np.isnan(epe(gt, gt, empty))
    assert np.isnan(d1(gt, gt, empty))
