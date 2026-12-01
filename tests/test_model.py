"""Model and loss tests."""
import numpy as np
import pytest
import torch

from src.cached import FEATURE_DIR
from src.data import kitti_available
from src.model import VARIANT_CHANNELS, UNet, refine_full_image
from src.train import build_input, masked_smooth_l1, preload


@pytest.mark.parametrize("variant", ["A", "B", "C"])
def test_untrained_model_reproduces_sgbm_exactly(variant):
    """Zero-initialised last conv -> delta = 0 -> prediction == filled SGBM disparity.
    Uses an odd size (375 x 1242) to also exercise the reflect-pad / crop-back path."""
    torch.manual_seed(0)
    model = UNet(VARIANT_CHANNELS[variant]).eval()
    x = torch.randn(1, VARIANT_CHANNELS[variant], 375, 1242)
    disp = torch.rand(1, 1, 375, 1242) * 100 + 1
    with torch.no_grad():
        pred = refine_full_image(model, x, disp)
    assert pred.shape == disp.shape
    assert torch.equal(pred, disp)


def test_loss_ignores_unlabeled_pixels():
    torch.manual_seed(0)
    gt = torch.rand(2, 1, 32, 64) * 50
    mask = torch.rand(2, 1, 32, 64) > 0.8
    gt[~mask] = 0.0  # unlabeled, like KITTI
    pred = gt + torch.randn_like(gt)
    pred_garbage = pred.clone()
    pred_garbage[~mask] = float("inf")  # even inf at unlabeled pixels must not matter
    assert torch.equal(masked_smooth_l1(pred, gt, mask), masked_smooth_l1(pred_garbage, gt, mask))


def test_loss_is_mean_over_labeled_pixels():
    gt = torch.zeros(1, 1, 2, 2)
    mask = torch.tensor([[[[True, True], [False, False]]]])
    pred = torch.tensor([[[[0.5, 3.0], [100.0, 100.0]]]])
    # smooth L1 (beta 1): 0.5 * 0.5^2 = 0.125 and 3 - 0.5 = 2.5 -> mean 1.3125
    assert torch.isclose(masked_smooth_l1(pred, gt, mask), torch.tensor(1.3125))


@pytest.mark.skipif(not (FEATURE_DIR / "params.json").exists() or not kitti_available(),
                    reason="feature cache not built or KITTI_ROOT not set")
def test_input_channels_and_finite():
    s = preload("val")[0]
    for v, c in VARIANT_CHANNELS.items():
        x = build_input(s, v)
        assert x.shape == (c,) + s["disp_filled"].shape and x.dtype == np.float32
        assert np.isfinite(x).all()
