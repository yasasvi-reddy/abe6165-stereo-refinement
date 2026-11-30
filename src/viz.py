"""Figures for sanity-checking data."""
import matplotlib

matplotlib.use("Agg")  # write files only, no GUI window
import matplotlib.pyplot as plt
import numpy as np


def save_scene_figure(sample, path, gt_key="gt_occ"):
    """Save left image, colormapped GT disparity, and valid mask stacked vertically.

    Unlabeled GT pixels are drawn black (masked array + cmap 'bad' colour), so they
    are clearly different from small disparities (dark purple in 'magma').
    """
    gt = sample[gt_key]
    mask = gt > 0
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("black")

    fig, axes = plt.subplots(3, 1, figsize=(12, 11))
    axes[0].imshow(sample["left"])
    axes[0].set_title(f"Scene {sample['scene_id']}: left image")

    im = axes[1].imshow(np.ma.masked_where(~mask, gt), cmap=cmap)
    axes[1].set_title(f"{gt_key} disparity (px), black = no label")
    fig.colorbar(im, ax=axes[1], fraction=0.02, pad=0.01)

    axes[2].imshow(mask, cmap="gray")
    axes[2].set_title(f"Valid mask ({100 * mask.mean():.1f}% labeled)")

    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
