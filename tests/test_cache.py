"""Feature-cache tests (skipped if cache/features has not been built)."""
import numpy as np
import pytest

from src.baselines import NUM_DISP
from src.data import kitti_available
from src.cached import FEATURE_DIR, FEATURE_KEYS, CachedKitti, compute_features, current_params

pytestmark = pytest.mark.skipif(not (FEATURE_DIR / "params.json").exists() or not kitti_available(),
                                reason="feature cache not built or KITTI_ROOT not set")

FLOAT_KEYS = ["disp_filled", "disp_right", "e_lr", "grad", "grad_log"]
BOOL_KEYS = ["lr_unknown", "filled_mask"]


def test_cache_matches_fresh_recomputation():
    s = CachedKitti("val")[0]
    fresh = compute_features(s["left"], s["right"], current_params())
    for k in FEATURE_KEYS:
        assert s[k].dtype == fresh[k].dtype, k
        assert np.array_equal(s[k], fresh[k]), k


def test_loader_returns_images_gt_and_features():
    s = CachedKitti("train")[0]
    for k in ["left", "right", "gt_noc", "gt_occ", "mask_noc", "mask_occ"] + FEATURE_KEYS:
        assert k in s, k


def test_all_200_scenes_shapes_finite_and_lr_unknown_at_right_border():
    ds = CachedKitti()
    assert len(ds) == 200
    for i in range(len(ds)):
        s = ds[i]
        H, W = s["left"].shape[:2]
        for k in FLOAT_KEYS:
            assert s[k].shape == (H, W) and s[k].dtype == np.float32, (s["scene_id"], k)
            assert np.isfinite(s[k]).all(), (s["scene_id"], k)
        for k in BOOL_KEYS:
            assert s[k].shape == (H, W) and s[k].dtype == bool, (s["scene_id"], k)
        # The right map is invalid in its last 127 columns AND in column 0 (OpenCV quirk), so
        # lr_unknown is either near the right border or a pixel whose match rounds to column 0.
        ys, xs = np.nonzero(s["lr_unknown"])
        match_col = np.rint(xs - s["disp_filled"][ys, xs])
        assert np.all((xs >= W - NUM_DISP) | (match_col == 0)), s["scene_id"]
        assert np.all(s["e_lr"][s["lr_unknown"]] == 0)
        assert s["disp_filled"].min() > 0  # dense, positive everywhere
