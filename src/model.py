"""Small U-Net that predicts a residual correction (delta) to the SGBM disparity.

Prediction = clamp(d_sgbm_filled + delta, min=0). The last conv is zero-initialised, so
an untrained network outputs delta = 0 and reproduces SGBM exactly.
The ONLY thing that differs between variants A/B/C is `in_channels`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

VARIANT_CHANNELS = {"A": 1, "B": 4, "C": 7}
PAD_MULTIPLE = 16  # 4 poolings of 2x


class DoubleConv(nn.Module):
    """(3x3 conv -> GroupNorm -> ReLU) x 2. GroupNorm instead of BatchNorm because it does
    not depend on batch size (we train with batch 8 but infer full images one at a time)."""

    def __init__(self, c_in, c_out, groups=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.GroupNorm(groups, c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.GroupNorm(groups, c_out), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    """Bilinear 2x upsampling, concatenate the skip connection, then DoubleConv."""

    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv = DoubleConv(c_in, c_out)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class UNet(nn.Module):
    """4 encoder levels (b, 2b, 4b, 8b channels) + bottleneck at 1/16 resolution."""

    def __init__(self, in_channels, base=24):
        super().__init__()
        b = base
        self.inc = DoubleConv(in_channels, b)
        self.down1 = DoubleConv(b, 2 * b)
        self.down2 = DoubleConv(2 * b, 4 * b)
        self.down3 = DoubleConv(4 * b, 8 * b)
        self.bottleneck = DoubleConv(8 * b, 8 * b)
        self.up1 = Up(16 * b, 4 * b)
        self.up2 = Up(8 * b, 2 * b)
        self.up3 = Up(4 * b, b)
        self.up4 = Up(2 * b, b)
        self.out = nn.Conv2d(b, 1, 1)
        nn.init.zeros_(self.out.weight)  # untrained model: delta = 0 -> prediction = SGBM
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        """x: (N, C, H, W) with H, W multiples of 16. Returns delta (N, 1, H, W) in px."""
        x1 = self.inc(x)
        x2 = self.down1(F.max_pool2d(x1, 2))
        x3 = self.down2(F.max_pool2d(x2, 2))
        x4 = self.down3(F.max_pool2d(x3, 2))
        x5 = self.bottleneck(F.max_pool2d(x4, 2))
        y = self.up1(x5, x4)
        y = self.up2(y, x3)
        y = self.up3(y, x2)
        y = self.up4(y, x1)
        return self.out(y)


def refine(model, x, disp):
    """Prediction = clamp(disp + delta, 0). x and disp are (N, C, H, W) / (N, 1, H, W)."""
    return torch.clamp(disp + model(x), min=0.0)


def refine_full_image(model, x, disp):
    """Full-image inference for any H, W: reflect-pad bottom/right to a multiple of 16,
    run, crop back. x: (1, C, H, W), disp: (1, 1, H, W)."""
    H, W = x.shape[-2:]
    ph, pw = (-H) % PAD_MULTIPLE, (-W) % PAD_MULTIPLE
    delta = model(F.pad(x, (0, pw, 0, ph), mode="reflect"))[..., :H, :W]
    return torch.clamp(disp + delta, min=0.0)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
