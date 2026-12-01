"""Region masks for error analysis. Every mask is intersected with the GT valid mask
of the label set being evaluated (noc or occ), so it only contains labeled pixels.
Regions can overlap (e.g. a boundary pixel can also be low-texture)."""
import cv2
import numpy as np

from src.baselines import NUM_DISP

REGION_NAMES = ["low_texture", "boundary", "left_border", "occluded_only", "everything_else"]


def boundary_mask(gt, valid, jump=3.0, window=7, dilate=2):
    """Labeled pixels that have another labeled pixel within a window x window
    neighbourhood whose GT disparity differs by > jump px; then dilated by `dilate` px.

    KITTI GT is unlabeled right at depth discontinuities (adjacent labeled pixels never
    differ by > 2 px), so a 3x3 check finds nothing; 7x7 reaches across the unlabeled gap.
    This is a sparse approximation (only boundaries LiDAR sampled on both sides) and is
    used for secondary analysis only.
    """
    # Neighbourhood max / min over labeled pixels only: unlabeled pixels get -inf / +inf
    # so they never win. "Some neighbour differs by > jump" == max > gt + jump or min < gt - jump.
    kernel = np.ones((window, window), np.uint8)
    nb_max = cv2.dilate(np.where(valid, gt, -1e9).astype(np.float32), kernel)
    nb_min = cv2.erode(np.where(valid, gt, 1e9).astype(np.float32), kernel)
    found = valid & ((nb_max - gt > jump) | (gt - nb_min > jump))
    grow = np.ones((2 * dilate + 1, 2 * dilate + 1), np.uint8)
    return cv2.dilate(found.astype(np.uint8), grow) > 0


def compute_regions(sample, grad, tau, labels="noc"):
    """Region masks for one scene, restricted to labeled pixels of `labels` ('noc'/'occ')."""
    valid = sample[f"mask_{labels}"]
    left_border = np.zeros_like(valid)
    left_border[:, :NUM_DISP] = True  # columns 0..127: no full disparity range to search
    masks = {
        "low_texture": valid & (grad < tau),
        # detect boundaries on the denser occ GT, whichever label set we score
        "boundary": valid & boundary_mask(sample["gt_occ"], sample["mask_occ"]),
        "left_border": valid & left_border,
        "occluded_only": valid & sample["mask_occ"] & ~sample["mask_noc"],
    }
    masks["everything_else"] = valid & ~np.logical_or.reduce(list(masks.values()))
    return masks
