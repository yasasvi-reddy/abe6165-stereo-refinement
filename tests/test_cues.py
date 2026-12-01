"""Cue and region tests on small synthetic arrays."""
import numpy as np

from src.baselines import RIGHT_INVALID_RAW
from src.cues import lr_inconsistency
from src.regions import boundary_mask


def test_e_lr_rules():
    H, W, d = 4, 30, 5.0
    disp_left = np.full((H, W), d, np.float32)
    right_raw = np.full((H, W), -int(d * 16), np.int16)  # perfectly consistent: d_R = -d_L
    right_raw[:, 20:] = RIGHT_INVALID_RAW                  # right-border failure columns
    right_raw[0, 10] = -9 * 16                             # one inconsistent match: |5 - 9| = 4

    e, unknown = lr_inconsistency(disp_left, right_raw, cap=10.0)
    assert np.all(e[:, :5] == 10.0) and not unknown[:, :5].any()  # x - d < 0: impossible -> cap
    assert e[0, 15] == 4.0                                          # 15 - 5 = 10 -> the bad match
    assert np.all(unknown[:, 25:]) and np.all(e[:, 25:] == 0.0)    # lands on x >= 20: unknown
    ok = np.ones((H, W), bool); ok[:, :5] = ok[:, 25:] = False; ok[0, 15] = False
    assert np.all(e[ok] == 0.0) and not unknown[ok].any()


def test_e_lr_clipped_to_cap():
    disp_left = np.full((2, 40), 5.0, np.float32)
    right_raw = np.full((2, 40), -30 * 16, np.int16)  # |5 - 30| = 25 > cap
    e, _ = lr_inconsistency(disp_left, right_raw, cap=10.0)
    assert e[:, 5:].max() == 10.0


def test_boundary_finds_jump_across_unlabeled_gap_not_slope():
    H, W = 20, 40
    gt = np.zeros((H, W), np.float32)
    gt[:, :18] = 10.0
    gt[:, 20:] = 20.0               # 10 px jump with a 2-column unlabeled gap (like KITTI)
    valid = gt > 0
    b = boundary_mask(gt, valid)
    assert b[:, 17].all() and b[:, 20].all()   # both sides found (3 px apart, within 7x7)
    assert b[:, 15].all() and not b[:, 14].any()  # dilated by exactly 2 px
    assert not b[:, :10].any()                 # far from the jump: nothing

    gt_wide = gt.copy()
    gt_wide[:, 20] = 0                         # 3-column gap: sides 4 px apart, beyond radius 3
    assert not boundary_mask(gt_wide, gt_wide > 0).any()  # known limit of the approximation

    slope = np.tile(np.arange(W, dtype=np.float32) * 0.4 + 5, (H, 1))  # 0.4 px/col ramp
    assert not boundary_mask(slope, slope > 0).any()  # max change over 7x7 = 2.4 px < 3
