"""Baseline tests. The real-scene tests are skipped if KITTI or the config is missing."""
import json
import subprocess
import sys

import numpy as np
import pytest

from src.baselines import (RIGHT_INVALID_RAW, fill_holes, make_sgbm, run_all, run_sgbm_left,
                           run_sgbm_right, to_float, valid_left)
from src.data import REPO_ROOT, KittiStereo, kitti_root

CONFIG = REPO_ROOT / "configs" / "baselines.json"
needs_data = pytest.mark.skipif(
    not (kitti_root() / "image_2").exists() or not CONFIG.exists(),
    reason="KITTI data or configs/baselines.json missing",
)


@pytest.fixture(scope="module")
def scene():
    return KittiStereo("val")[0]


@pytest.fixture(scope="module")
def params():
    return json.loads(CONFIG.read_text())


# ---------- fill ----------

def test_fill_rule_on_small_example():
    disp = np.array([[0, 5, 0, 0, 7, 0],      # border hole -> right neighbour; others -> left
                     [0, 0, 0, 0, 0, 0]], np.float32)  # empty row -> scene median
    valid = disp > 0
    out = fill_holes(disp, valid)
    assert out[0].tolist() == [5, 5, 5, 5, 7, 7]
    assert out[1].tolist() == [6] * 6  # median of {5, 7}


def test_fill_leaves_no_holes_and_keeps_valid_pixels():
    rng = np.random.default_rng(0)
    disp = rng.uniform(1, 100, (40, 60)).astype(np.float32)
    valid = rng.random(disp.shape) > 0.6  # 60% holes
    valid[5] = False  # one fully empty row
    out = fill_holes(disp, valid)
    assert np.isfinite(out).all() and (out > 0).all()
    assert np.array_equal(out[valid], disp[valid])


# ---------- real scene ----------

@needs_data
def test_shapes_and_int16(scene, params):
    raw, ms = run_all(scene["left"], scene["right"], params)
    assert set(raw) == {"bm_left", "sgbm_left", "sgbm_right", "wls_left"}
    for arr in raw.values():
        assert arr.shape == scene["left"].shape[:2]
        assert arr.dtype == np.int16
    assert all(t > 0 for t in ms.values())


@needs_data
def test_right_disparity_sign_convention(scene, params):
    """d_R <= 0, and d_L(x, y) + d_R(x - d_L(x, y), y) ~ 0 (the M3 LR-consistency formula)."""
    sg = make_sgbm(params["sgbm"]["block_size"], params["sgbm"]["uniqueness_ratio"])
    dl_raw = run_sgbm_left(sg, scene["left"], scene["right"])
    dr_raw = run_sgbm_right(sg, scene["left"], scene["right"])
    right_valid = dr_raw > RIGHT_INVALID_RAW
    assert (dr_raw[right_valid] <= 0).all()

    dl, dr = to_float(dl_raw), to_float(dr_raw)
    y, x = np.nonzero(valid_left(dl_raw))
    xr = np.round(x - dl[y, x]).astype(int)  # matching column in the right image
    ok = (xr >= 0) & right_valid[y, np.clip(xr, 0, None)]
    e_lr = np.abs(dl[y[ok], x[ok]] + dr[y[ok], xr[ok]])
    assert np.median(e_lr) < 0.5
    assert (e_lr < 1).mean() > 0.9


# ---------- script guard ----------

def test_run_baselines_refuses_test_without_final():
    r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "run_baselines.py"),
                        "--split", "test"], capture_output=True, text=True)
    assert r.returncode != 0
    assert "refusing" in r.stderr
