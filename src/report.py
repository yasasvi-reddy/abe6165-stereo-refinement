"""Shared helpers for the M5b and M6 reports: load checkpoints, predict full images,
count errors per region, format mean +- std, draw figures."""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.cues import load_cues_config
from src.data import REPO_ROOT
from src.metrics import error_counts
from src.model import VARIANT_CHANNELS, UNet, refine_full_image
from src.regions import compute_regions
from src.train import CKPT_DIR, build_input

SEEDS = [0, 1, 2]
VARIANTS = ["A", "B", "C"]
REGIONS = ["low_texture", "boundary", "left_border", "occluded_only", "filled", "everything_else", "all"]
NAMES = {"bm": "BM", "sgbm": "SGBM", "wls": "SGBM+WLS", "A": "A: disp", "B": "B: disp+RGB",
         "C": "C: disp+RGB+cues"}
# categorical slots 1-5 of the validated palette (see M6 notes), fixed per method
COLORS = {"sgbm": "#2a78d6", "wls": "#eb6834", "A": "#1baf7a", "B": "#eda100", "C": "#e87ba4"}
MPS = torch.device("mps")
FIG_DIR = REPO_ROOT / "results" / "figures"
TAU = load_cues_config()["tau_low_texture"]


def load_model(variant, seed, tag=""):
    ckpt = torch.load(CKPT_DIR / f"{variant}_seed{seed}{tag}_best.pt", map_location="cpu")
    model = UNet(VARIANT_CHANNELS[variant])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(MPS).eval(), ckpt


@torch.no_grad()
def predict(model, variant, scenes):
    out = []
    for s in scenes:
        x = torch.from_numpy(build_input(s, variant))[None].to(MPS)
        d = torch.from_numpy(s["disp_filled"])[None, None].to(MPS)
        out.append(refine_full_image(model, x, d)[0, 0].cpu().numpy())
    return out


def region_masks(s, labels):
    """The six analysis regions + 'all' for one scene (needs the cached grad and filled_mask)."""
    m = compute_regions(s, s["grad"], TAU, labels)
    valid = s[f"mask_{labels}"]
    m["filled"] = valid & s["filled_mask"]
    others = [m[k] for k in ("low_texture", "boundary", "left_border", "occluded_only", "filled")]
    m["everything_else"] = valid & ~np.logical_or.reduce(others)
    m["all"] = valid
    return m


def per_scene_counts(scenes, preds_by_method):
    """{(method, scene_id, labels, region): (n, sum_err, n_bad)} for every method's predictions."""
    out = {}
    for i, s in enumerate(scenes):
        masks = {lab: region_masks(s, lab) for lab in ("noc", "occ")}
        for method, preds in preds_by_method.items():
            for lab in ("noc", "occ"):
                for r in REGIONS:
                    out[(method, s["scene_id"], lab, r)] = error_counts(preds[i], s[f"gt_{lab}"], masks[lab][r])
    return out


def pooled(counts, method, lab, region, kind):
    """Pooled EPE or D1 for one method over all scenes in `counts`."""
    n = e = b = 0
    for (m, _, l, r), (cn, ce, cb) in counts.items():
        if m == method and l == lab and r == region:
            n, e, b = n + cn, e + ce, b + cb
    if n == 0:
        return float("nan")
    return e / n if kind == "epe" else 100 * b / n


def stat(counts, method, lab, region, kind):
    """(mean, sample std) over seeds for a CNN variant ('A' -> 'A0','A1','A2'); (value, nan) otherwise."""
    if method in VARIANTS:
        vals = [pooled(counts, f"{method}{s}", lab, region, kind) for s in SEEDS]
        return float(np.mean(vals)), float(np.std(vals, ddof=1))
    return pooled(counts, method, lab, region, kind), float("nan")


def fmt(mean, sd, f=".2f"):
    if np.isnan(mean):
        return "-"
    return f"{mean:{f}}" if np.isnan(sd) else f"{mean:{f}} ± {sd:{f}}"


def read_curve(variant, seed, tag):
    with open(REPO_ROOT / "results" / f"train_{variant}_seed{seed}{tag}.csv") as f:
        return list(csv.DictReader(f))


def plot_curves(tag, sgbm_d1, out, title):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for v in VARIANTS:
        logs = [read_curve(v, s, tag) for s in SEEDS]
        ep = np.array([int(r["epoch"]) for r in logs[0]])
        d1 = np.array([[float(r["d1_noc"]) for r in log] for log in logs])
        loss = np.array([[float(r["train_loss"]) if r["train_loss"] else np.nan for r in log] for log in logs])
        for ax, y, sl in ((axes[0], loss, slice(1, None)), (axes[1], d1, slice(None))):
            y, e = y[:, sl], ep[sl]
            ax.fill_between(e, y.min(0), y.max(0), color=COLORS[v], alpha=0.15, linewidth=0)
            ax.plot(e, y.mean(0), color=COLORS[v], linewidth=2, label=NAMES[v])
            ax.annotate(v, (e[-1], y.mean(0)[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=10, color="#333333")
    axes[1].axhline(sgbm_d1, color="#888888", linestyle="--", linewidth=1.5)
    axes[1].annotate(f"SGBM {sgbm_d1:.2f}%", (0.5, sgbm_d1), xytext=(0, 4), textcoords="offset points",
                     fontsize=9, color="#555555")
    axes[0].set(title="Training loss (smooth L1, occ px)", xlabel="epoch")
    axes[1].set(title="Val D1 noc (%), epoch 0 = untrained = SGBM", xlabel="epoch")
    for ax in axes:
        ax.grid(color="#e6e6e6", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def plot_qualitative(s, panels, out, title):
    """Left image, GT, then one |error| map per (name, prediction) in `panels`."""
    gt, mask = s["gt_occ"], s["mask_occ"]
    rows = (2 + len(panels) + 1) // 2
    fig, ax = plt.subplots(rows, 2, figsize=(16, 2.6 * rows))
    ax[0, 0].imshow(s["left"])
    ax[0, 0].set_title(title)
    dcm = plt.get_cmap("magma").copy()
    dcm.set_bad("black")
    ax[0, 1].imshow(np.ma.masked_where(~mask, gt), cmap=dcm)
    ax[0, 1].set_title("GT disparity (occ), black = no label")
    ecm = plt.get_cmap("inferno").copy()
    ecm.set_bad("black")
    for a, (name, p) in zip(ax.flat[2:], panels):
        im = a.imshow(np.ma.masked_where(~mask, np.abs(p - gt)), cmap=ecm, vmin=0, vmax=10)
        n, e, b = error_counts(p, s["gt_noc"], s["mask_noc"])
        a.set_title(f"{name} |error|: EPE {e / n:.2f} px, D1 {100 * b / n:.1f}% (noc)")
    fig.colorbar(im, ax=ax[1:, :], fraction=0.015, pad=0.01, label="|error| px (clipped at 10)")
    for a in ax.flat:
        a.axis("off")
    fig.savefig(out, dpi=90, bbox_inches="tight")
    plt.close(fig)
