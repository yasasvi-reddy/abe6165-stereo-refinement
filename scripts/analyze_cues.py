"""M3 checks on the VAL split: do the cues predict SGBM error? How do baselines do per region?

Writes:
  results/cue_analysis.md        e_LR bins, gradient deciles, Spearman, region pixel counts
  results/baselines_regions.md   EPE / D1 per region for BM, SGBM, WLS
  results/figures/cues_<scene>.png, results/figures/boundary_<scene>.png
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import dense_prediction, run_all
from src.cues import load_cues_config, lr_inconsistency, window_gradient
from src.data import REPO_ROOT, KittiStereo
from src.metrics import error_counts
from src.regions import REGION_NAMES, compute_regions

PARAMS = json.loads((REPO_ROOT / "configs" / "baselines.json").read_text())
CUES = load_cues_config()
METHODS = {"bm": "bm_left", "sgbm": "sgbm_left", "wls": "wls_left"}
FIG_SCENES = ["000000", "000050", "000120"]


def scene_outputs(s):
    """Raw maps, dense predictions and the two cues for one scene."""
    raw, _ = run_all(s["left"], s["right"], PARAMS)
    preds = {m: dense_prediction(raw[k])[0] for m, k in METHODS.items()}
    e_lr, lr_unknown = lr_inconsistency(preds["sgbm"], raw["sgbm_right"], CUES["e_lr_cap"])
    grad = window_gradient(s["left"], CUES["gradient_window"], CUES["gaussian_sigma"])
    return raw, preds, e_lr, lr_unknown, grad


def rankdata(x):
    """Ranks with ties given their average rank (what Spearman needs; e_LR has many ties)."""
    uniq, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    first = np.cumsum(counts) - counts  # 0-based rank where each tie group starts
    return (first + (counts + 1) / 2.0)[inv]


def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def bin_table(title, labels, groups, err, gt):
    """Markdown table: share of pixels, EPE, D1 for each boolean group."""
    lines = [f"### {title}", "", "| bin | % of labeled px | EPE (px) | D1 (%) |", "|---|---|---|---|"]
    for lab, g in zip(labels, groups):
        n = g.sum()
        if n == 0:
            lines.append(f"| {lab} | 0.00 | - | - |")
            continue
        e = err[g]
        bad = (e > 3) & (e > 0.05 * gt[g])
        lines.append(f"| {lab} | {100 * n / len(err):.2f} | {e.mean():.3f} | {100 * bad.mean():.2f} |")
    return lines


def save_figure(s, preds, e_lr, lr_unknown, grad):
    tau = CUES["tau_low_texture"]
    gt, mask = s["gt_occ"], s["mask_occ"]
    bad_cmap = lambda name: (c := plt.get_cmap(name).copy(), c.set_bad("black"))[0]
    regions = compute_regions(s, grad, tau, "occ")

    fig, ax = plt.subplots(3, 2, figsize=(16, 8))
    ax[0, 0].imshow(s["left"])
    ax[0, 0].set_title(f"Scene {s['scene_id']}: left image")
    err = np.ma.masked_where(~mask, np.abs(preds["sgbm"] - gt))
    im = ax[0, 1].imshow(err, cmap=bad_cmap("inferno"), vmin=0, vmax=10)
    ax[0, 1].set_title("SGBM |error| (filled, occ GT; black = no label)")
    fig.colorbar(im, ax=ax[0, 1], fraction=0.02, pad=0.01)
    lr_cmap = plt.get_cmap("viridis").copy()
    lr_cmap.set_bad("white")
    im = ax[1, 0].imshow(np.ma.masked_where(lr_unknown, e_lr), cmap=lr_cmap, vmin=0,
                         vmax=CUES["e_lr_cap"])
    ax[1, 0].set_title(f"e_LR (px, cap {CUES['e_lr_cap']:.0f}; bright = unreliable, white = lr_unknown)")
    fig.colorbar(im, ax=ax[1, 0], fraction=0.02, pad=0.01)
    im = ax[1, 1].imshow(grad, cmap="gray", vmax=np.percentile(grad, 99))
    ax[1, 1].set_title(f"{CUES['gradient_window']}x{CUES['gradient_window']} window gradient")
    fig.colorbar(im, ax=ax[1, 1], fraction=0.02, pad=0.01)
    ax[2, 0].imshow(grad < tau, cmap="gray")
    ax[2, 0].set_title(f"Low texture (gradient < tau = {tau:.2f}), all pixels")
    # labeled pixels coloured by region (later regions drawn on top)
    overlay = np.zeros(gt.shape + (3,))
    colors = {"everything_else": (0.35, 0.35, 0.35), "low_texture": (0.2, 0.5, 1.0),
              "boundary": (1.0, 0.3, 0.2), "left_border": (0.2, 0.8, 0.3),
              "occluded_only": (1.0, 0.85, 0.1)}
    for name in ["everything_else", "low_texture", "left_border", "occluded_only", "boundary"]:
        overlay[regions[name]] = colors[name]
    ax[2, 1].imshow(overlay)
    ax[2, 1].set_title("Regions on labeled px: grey other, blue low-tex, green left border,\n"
                       "yellow occluded-only, red boundary", fontsize=9)
    for a in ax.flat:
        a.axis("off")
    out = REPO_ROOT / "results" / "figures" / f"cues_{s['scene_id']}.png"
    fig.savefig(out, dpi=90, bbox_inches="tight")
    plt.close(fig)


def save_boundary_figure(s, grad):
    """Left image and GT with the boundary region (labeled occ px) drawn in red."""
    b = compute_regions(s, grad, CUES["tau_low_texture"], "occ")["boundary"]
    fig, ax = plt.subplots(2, 1, figsize=(14, 8.5))
    img = s["left"].astype(float) / 255
    img[b] = (1.0, 0.0, 0.0)
    ax[0].imshow(img)
    ax[0].set_title(f"Scene {s['scene_id']}: boundary region in red "
                    f"({b.sum()} px = {100 * b.sum() / s['mask_occ'].sum():.1f}% of labeled occ px)")
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("black")
    ax[1].imshow(np.ma.masked_where(~s["mask_occ"], s["gt_occ"]), cmap=cmap)
    ys, xs = np.nonzero(b)
    ax[1].scatter(xs, ys, s=0.3, c="cyan", linewidths=0)
    ax[1].set_title("GT disparity (occ) with boundary pixels in cyan")
    for a in ax:
        a.axis("off")
    fig.savefig(REPO_ROOT / "results" / "figures" / f"boundary_{s['scene_id']}.png",
                dpi=90, bbox_inches="tight")
    plt.close(fig)


def main():
    tau = CUES["tau_low_texture"]
    ds = KittiStereo("val")
    # pixel-level arrays over labeled noc val pixels (for bins and Spearman)
    E_LR, UNK, GRAD, ERR, GT = [], [], [], [], []
    # region counts: (method, labels, region) -> [n, sum_err, n_bad]
    reg = {}
    for i in range(len(ds)):
        s = ds[i]
        _, preds, e_lr, lr_unknown, grad = scene_outputs(s)
        m = s["mask_noc"]
        E_LR.append(e_lr[m]); UNK.append(lr_unknown[m]); GRAD.append(grad[m])
        ERR.append(np.abs(preds["sgbm"] - s["gt_noc"])[m]); GT.append(s["gt_noc"][m])
        for labels in ("noc", "occ"):
            masks = compute_regions(s, grad, tau, labels)
            masks["all"] = s[f"mask_{labels}"]
            for method, pred in preds.items():
                for name, rm in masks.items():
                    c = error_counts(pred, s[f"gt_{labels}"], rm)
                    acc = reg.setdefault((method, labels, name), np.zeros(3))
                    acc += c
        print(f"\rval {i + 1}/{len(ds)}", end="", flush=True)
    print()
    e_lr, unk, grad, err, gt = map(np.concatenate, (E_LR, UNK, GRAD, ERR, GT))

    cap = CUES["e_lr_cap"]
    edges = [0, 0.5, 1, 2, 5, cap]
    # lr_unknown pixels have e_LR = 0 by convention, so keep them out of the numeric bins
    lr_labels = ([f"[{a}, {b})" for a, b in zip(edges[:-1], edges[1:])]
                 + [f"cap (= {cap:.0f}): measured >= {cap:.0f} or impossible match", "lr_unknown (d_R invalid)"])
    lr_groups = ([~unk & (e_lr >= a) & (e_lr < b) for a, b in zip(edges[:-1], edges[1:])]
                 + [~unk & (e_lr >= cap), unk])
    dec = np.percentile(grad, np.arange(0, 101, 10))
    g_labels = [f"D{k + 1}: [{dec[k]:.1f}, {dec[k + 1]:.1f}{']' if k == 9 else ')'}" for k in range(10)]
    g_groups = [(grad >= dec[k]) & ((grad < dec[k + 1]) if k < 9 else (grad <= dec[k + 1]))
                for k in range(10)]

    md = ["# Cue analysis (val split, SGBM prediction, noc labeled pixels)", "",
          f"Labeled noc pixels: {len(err)}. Cues: e_LR cap {cap}, gradient window "
          f"{CUES['gradient_window']}, tau {tau}.", ""]
    md += bin_table("SGBM error by e_LR bin", lr_labels, lr_groups, err, gt) + [""]
    md += bin_table("SGBM error by gradient decile (D1 = lowest texture)", g_labels, g_groups, err, gt) + [""]
    md += ["### Spearman rank correlation with |SGBM error|", "",
           f"- e_LR vs |error|, all labeled px (lr_unknown counted as e_LR = 0): {spearman(e_lr, err):+.3f}",
           f"- e_LR vs |error|, excluding lr_unknown px: {spearman(e_lr[~unk], err[~unk]):+.3f}",
           f"- window gradient vs |error|: {spearman(grad, err):+.3f}", ""]
    md += ["### Region pixel counts (val; regions overlap, so rows need not sum to the total)", "",
           "| region | noc px | % of noc | occ px | % of occ |", "|---|---|---|---|---|"]
    for name in REGION_NAMES + ["all"]:
        n_noc, n_occ = reg[("sgbm", "noc", name)][0], reg[("sgbm", "occ", name)][0]
        md.append(f"| {name} | {int(n_noc)} | {100 * n_noc / reg[('sgbm', 'noc', 'all')][0]:.2f} | "
                  f"{int(n_occ)} | {100 * n_occ / reg[('sgbm', 'occ', 'all')][0]:.2f} |")
    (REPO_ROOT / "results" / "cue_analysis.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    rt = ["# Baselines per region (val split, pooled over pixels)", "",
          "Regions overlap; `everything_else` = labeled pixels in none of the others. "
          "`occluded_only` is empty for noc by definition.", "",
          "| region | method | EPE noc | D1 noc | EPE occ | D1 occ |", "|---|---|---|---|---|---|"]
    for name in REGION_NAMES + ["all"]:
        for method in METHODS:
            cells = []
            for labels in ("noc", "occ"):
                n, e, b = reg[(method, labels, name)]
                cells += [f"{e / n:.3f}", f"{100 * b / n:.2f}"] if n else ["-", "-"]
            rt.append(f"| {name} | {method} | " + " | ".join(cells) + " |")
    (REPO_ROOT / "results" / "baselines_regions.md").write_text("\n".join(rt) + "\n")
    print("\n" + "\n".join(rt))

    # figures: these scenes are only displayed, nothing is tuned on them
    full = KittiStereo()
    for sid in FIG_SCENES:
        s = full[full.scene_ids.index(sid)]
        _, preds, e_lr_map, unk_map, grad_map = scene_outputs(s)
        save_figure(s, preds, e_lr_map, unk_map, grad_map)
        save_boundary_figure(s, grad_map)
    print("figures saved for", FIG_SCENES)


if __name__ == "__main__":
    main()
