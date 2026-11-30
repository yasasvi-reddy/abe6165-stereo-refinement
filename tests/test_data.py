"""Loader and split tests (need the real KITTI data; skipped if it is missing)."""
import numpy as np
import pytest

from src.data import KittiStereo, kitti_root, load_splits

pytestmark = pytest.mark.skipif(
    not (kitti_root() / "image_2").exists(), reason="KITTI data not found (set KITTI_ROOT)"
)


def test_one_scene_shapes_and_dtypes():
    s = KittiStereo()[0]
    h, w = s["gt_noc"].shape
    assert s["left"].shape == s["right"].shape == (h, w, 3)
    assert s["left"].dtype == s["right"].dtype == np.uint8
    for k in ("gt_noc", "gt_occ"):
        assert s[k].shape == (h, w) and s[k].dtype == np.float32
    for k in ("mask_noc", "mask_occ"):
        assert s[k].shape == (h, w) and s[k].dtype == bool
    assert s["mask_occ"].any()  # some pixels labeled


def test_noc_mask_subset_of_occ_mask_every_scene():
    ds = KittiStereo()
    assert len(ds) == 200
    for i in range(len(ds)):
        s = ds[i]
        assert not (s["mask_noc"] & ~s["mask_occ"]).any(), f"scene {s['scene_id']}"


def test_splits_sizes_and_no_overlap():
    sp = load_splits()
    train, val, test = set(sp["train"]), set(sp["val"]), set(sp["test"])
    assert (len(train), len(val), len(test)) == (140, 20, 40)
    assert not (train & val) and not (train & test) and not (val & test)
    assert len(train | val | test) == 200
