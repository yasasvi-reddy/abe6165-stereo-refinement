"""Qualitative baseline figures from the cached raw maps (run run_baselines.py first).

  python scripts/plot_baselines.py 000000 000120

Left column: predictions as the matcher produced them (holes in black).
Right column: absolute error of the hole-filled prediction (what is scored),
shown only where GT (occ) is valid; black elsewhere.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import dense_prediction, to_float, valid_left
from src.data import REPO_ROOT, KittiStereo
from src.metrics import d1, epe

CACHE_DIR = REPO_ROOT / "cache"
ERR_MAX = 10.0  # px; colour scale for error maps (errors above this saturate)


def plot_scene(sid, ds):
    s = ds[ds.scene_ids.index(sid)]
    gt, mask = s["gt_occ"], s["mask_occ"]
    vmax = np.percentile(gt[mask], 99)  # shared disparity colour scale for all panels

    disp_cmap = plt.get_cmap("magma").copy()
    disp_cmap.set_bad("black")
    err_cmap = plt.get_cmap("inferno").copy()
    err_cmap.set_bad("black")

    fig, ax = plt.subplots(4, 2, figsize=(16, 10))
    ax[0, 0].imshow(s["left"])
    ax[0, 0].set_title(f"Scene {sid}: left image")
    ax[0, 1].imshow(np.ma.masked_where(~mask, gt), cmap=disp_cmap, vmin=0, vmax=vmax)
    ax[0, 1].set_title("GT disparity (occ), black = no label")

    for row, (name, key) in enumerate([("BM", "bm_left"), ("SGBM", "sgbm_left"),
                                       ("SGBM+WLS", "wls_left")], start=1):
        raw = np.load(CACHE_DIR / f"{sid}_{key}.npy")
        pred, density = dense_prediction(raw)
        ax[row, 0].imshow(np.ma.masked_where(~valid_left(raw), to_float(raw)),
                          cmap=disp_cmap, vmin=0, vmax=vmax)
        ax[row, 0].set_title(f"{name} raw prediction (density {density:.2f}, black = hole)")
        err = np.abs(pred - gt)
        im = ax[row, 1].imshow(np.ma.masked_where(~mask, err), cmap=err_cmap, vmin=0, vmax=ERR_MAX)
        ax[row, 1].set_title(f"{name} |error| after fill: EPE {epe(pred, gt, mask):.2f} px, "
                             f"D1 {d1(pred, gt, mask):.1f}% (occ)")
    fig.colorbar(im, ax=ax[:, 1], fraction=0.015, pad=0.01, label=f"|error| px (clipped at {ERR_MAX:.0f})")
    for a in ax.flat:
        a.axis("off")
    out = REPO_ROOT / "results" / "figures" / f"baselines_{sid}.png"
    fig.savefig(out, dpi=90, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


if __name__ == "__main__":
    ds = KittiStereo()
    for sid in sys.argv[1:] or ["000000", "000050", "000120"]:
        if not (CACHE_DIR / f"{sid}_bm_left.npy").exists():
            sys.exit(f"no cached maps for {sid}; run run_baselines.py on its split first")
        plot_scene(sid, ds)
