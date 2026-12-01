"""Classical stereo baselines: StereoBM, StereoSGBM, SGBM + WLS.

OpenCV matchers return int16 disparity multiplied by 16 ("raw"). We keep raw
maps for caching and convert with to_float() only when scoring.

Validity of raw maps:
  - Left maps (BM, SGBM, WLS): a pixel is a valid prediction iff
    0 < raw < NUM_DISP * 16, i.e. inside the matcher's search range.
    OpenCV marks failures with (minDisparity - 1) * 16 = -16.
  - WLS can also output the int16 extremes -32768 and +32767 where the filter is
    numerically unstable (near 0/0 in its normalisation; more frequent with small
    sigmaColor). The range rule turns both into holes. BM and SGBM never produce
    out-of-range values, so the rule changes nothing for them.
  - Right map (from createRightMatcher): disparities are <= 0 (see CLAUDE.md for
    the sign convention). Failures are (minDisp_R - 1) * 16 with
    minDisp_R = -(NUM_DISP - 1), i.e. -NUM_DISP * 16 = -2048. It occurs exactly in
    column 0 and the last NUM_DISP - 1 columns of the right map, nowhere else.
"""
import time

import cv2
import numpy as np

# GT goes up to ~230 px, but only 0.008% of labeled pixels exceed 128 px (M1 inspection).
NUM_DISP = 128
RIGHT_INVALID_RAW = -NUM_DISP * 16  # failure value in the right-view raw map


# ---------- matchers ----------

def make_bm(block_size):
    """StereoBM with OpenCV defaults except disparity range and block size."""
    return cv2.StereoBM_create(numDisparities=NUM_DISP, blockSize=block_size)


def make_sgbm(block_size, uniqueness_ratio):
    channels = 3  # we feed colour images; P1/P2 scale with channels * blockSize^2
    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=NUM_DISP,
        blockSize=block_size,
        P1=8 * channels * block_size**2,
        P2=32 * channels * block_size**2,
        disp12MaxDiff=1,
        uniquenessRatio=uniqueness_ratio,
        speckleWindowSize=100,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def run_bm(matcher, left_rgb, right_rgb):
    """BM needs single-channel uint8 input. Returns raw int16 (disp * 16)."""
    gl = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2GRAY)
    gr = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2GRAY)
    return matcher.compute(gl, gr)


def run_sgbm_left(matcher, left_rgb, right_rgb):
    return matcher.compute(left_rgb, right_rgb)


def run_sgbm_right(left_matcher, left_rgb, right_rgb):
    """Right-view disparity. Note the swapped argument order: (right, left)."""
    right_matcher = cv2.ximgproc.createRightMatcher(left_matcher)
    return right_matcher.compute(right_rgb, left_rgb)


def run_wls(left_matcher, disp_left, disp_right, left_rgb, lam, sigma_color):
    """Edge-aware WLS filter guided by the left image, using both left and right
    maps (the right map gives a left-right consistency confidence). Returns raw int16."""
    wls = cv2.ximgproc.createDisparityWLSFilter(left_matcher)
    wls.setLambda(lam)
    wls.setSigmaColor(sigma_color)
    return wls.filter(disp_left, left_rgb, disparity_map_right=disp_right)


def run_all(left_rgb, right_rgb, params):
    """Run all three methods with params from configs/baselines.json.

    Returns (raw_maps, runtimes_ms). WLS runtime includes the left and right
    SGBM passes it depends on, since that is its real cost per image.
    """
    raw, t = {}, {}

    bm = make_bm(params["bm"]["block_size"])
    t0 = time.perf_counter()
    raw["bm_left"] = run_bm(bm, left_rgb, right_rgb)
    t["bm"] = 1000 * (time.perf_counter() - t0)

    sg = make_sgbm(params["sgbm"]["block_size"], params["sgbm"]["uniqueness_ratio"])
    t0 = time.perf_counter()
    raw["sgbm_left"] = run_sgbm_left(sg, left_rgb, right_rgb)
    t["sgbm"] = 1000 * (time.perf_counter() - t0)

    t0 = time.perf_counter()
    raw["sgbm_right"] = run_sgbm_right(sg, left_rgb, right_rgb)
    raw["wls_left"] = run_wls(sg, raw["sgbm_left"], raw["sgbm_right"], left_rgb,
                              params["wls"]["lambda"], params["wls"]["sigma_color"])
    t["wls"] = t["sgbm"] + 1000 * (time.perf_counter() - t0)
    return raw, t


# ---------- raw -> scored prediction ----------

def to_float(raw):
    return raw.astype(np.float32) / 16.0


def valid_left(raw):
    """Valid = positive and inside the search range (see module docstring)."""
    return (raw > 0) & (raw < NUM_DISP * 16)


def fill_holes(disp, valid):
    """Make a disparity map dense (same rule for every method).

    1. Each hole takes the value of the nearest valid pixel to its LEFT on the same row.
       (Holes in a left-view map are mostly occlusions, which belong to the background,
       and the background is on the left side of the occluding object.)
    2. Holes with no valid pixel to the left (e.g. the left image border) take the
       nearest valid pixel to the RIGHT.
    3. Anything still empty (a row with no valid pixel) gets the scene median.
    """
    H, W = disp.shape
    cols = np.broadcast_to(np.arange(W), (H, W))
    rows = np.arange(H)[:, None]

    # index of the last valid pixel at or before x (-1 if none)
    left_idx = np.maximum.accumulate(np.where(valid, cols, -1), axis=1)
    # index of the first valid pixel at or after x (W if none); scan the reversed row
    right_idx = np.minimum.accumulate(np.where(valid, cols, W)[:, ::-1], axis=1)[:, ::-1]

    out = disp.astype(np.float32).copy()
    use_left = ~valid & (left_idx >= 0)
    out[use_left] = disp[rows, np.clip(left_idx, 0, W - 1)][use_left]
    use_right = ~valid & (left_idx < 0) & (right_idx < W)
    out[use_right] = disp[rows, np.clip(right_idx, 0, W - 1)][use_right]
    rest = ~valid & (left_idx < 0) & (right_idx >= W)
    out[rest] = np.median(disp[valid]) if valid.any() else 0.0
    return out


def dense_prediction(raw):
    """raw int16 left map -> (dense float disparity in px, density of raw output)."""
    valid = valid_left(raw)
    return fill_holes(to_float(raw), valid), float(valid.mean())
