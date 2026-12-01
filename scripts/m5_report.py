"""M5 report on the VAL split (never test). Loads the best checkpoint of every run.

Writes results/m5_val_summary.md, results/figures/m5_training_curves.png and
results/figures/m5_qualitative_<scene>.png.
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import csv
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import dense_prediction
from src.cached import CachedKitti
from src.cues import load_cues_config
from src.data import REPO_ROOT, load_splits
from src.metrics import error_counts
from src.model import VARIANT_CHANNELS, UNet, count_params, refine_full_image
from src.regions import compute_regions
from src.train import CKPT_DIR, build_input

SEEDS = [0, 1, 2]
VARIANTS = ["A", "B", "C"]
COLORS = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a"}  # categorical slots 1-3 (validated)
REGIONS = ["low_texture", "boundary", "left_border", "occluded_only", "filled", "everything_else", "all"]
mps = torch.device("mps")
FIG_DIR = REPO_ROOT / "results" / "figures"

# ---------- data and predictions ----------
cached = CachedKitti("val")
val = [cached[i] for i in range(len(cached))]
tau = load_cues_config()["tau_low_texture"]

baselines_params = json.loads((REPO_ROOT / "configs" / "baselines.json").read_text())
baselines_params.pop("_note", None)
assert json.loads((REPO_ROOT / "cache" / "params.json").read_text()) == baselines_params, "stale WLS cache"
preds = {"sgbm": [s["disp_filled"] for s in val],
         "wls": [dense_prediction(np.load(REPO_ROOT / "cache" / f"{s['scene_id']}_wls_left.npy"))[0] for s in val]}


def load_model(variant, seed):
    ckpt = torch.load(CKPT_DIR / f"{variant}_seed{seed}_best.pt", map_location="cpu")
    model = UNet(VARIANT_CHANNELS[variant])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(mps).eval(), ckpt


@torch.no_grad()
def run_model(model, variant, scenes):
    out = []
    for s in scenes:
        x = torch.from_numpy(build_input(s, variant))[None].to(mps)
        d = torch.from_numpy(s["disp_filled"])[None, None].to(mps)
        out.append(refine_full_image(model, x, d)[0, 0].cpu().numpy())
    return out


runs = [(v, s) for v in VARIANTS for s in SEEDS if (CKPT_DIR / f"{v}_seed{s}_best.pt").exists()]
best_epochs = {}
for v, seed in runs:
    model, ckpt = load_model(v, seed)
    preds[f"{v}{seed}"] = run_model(model, v, val)
    best_epochs[(v, seed)] = ckpt["epoch"]

# ---------- metrics per method and region ----------
def region_masks(s, labels):
    m = compute_regions(s, s["grad"], tau, labels)
    valid = s[f"mask_{labels}"]
    m["filled"] = valid & s["filled_mask"]
    others = [m[k] for k in ("low_texture", "boundary", "left_border", "occluded_only", "filled")]
    m["everything_else"] = valid & ~np.logical_or.reduce(others)  # now also excludes filled
    m["all"] = valid
    return m


masks = [{lab: region_masks(s, lab) for lab in ("noc", "occ")} for s in val]
counts = {}  # (method, labels, region) -> [n, err, bad]
for method, plist in preds.items():
    for s, p, mk in zip(val, plist, masks):
        for lab in ("noc", "occ"):
            for r in REGIONS:
                acc = counts.setdefault((method, lab, r), np.zeros(3))
                acc += error_counts(p, s[f"gt_{lab}"], mk[lab][r])


def metric(method, lab, r, kind):
    n, e, b = counts[(method, lab, r)]
    if n == 0:
        return float("nan")
    return e / n if kind == "epe" else 100 * b / n


def cell(variant, lab, r, kind, fmt):
    """mean ± sample std over seeds for a CNN variant; plain value for a baseline."""
    if variant in ("sgbm", "wls"):
        v = metric(variant, lab, r, kind)
        return "-" if np.isnan(v) else f"{v:{fmt}}"
    vals = [metric(f"{variant}{s}", lab, r, kind) for s in SEEDS if (variant, s) in best_epochs]
    if not vals or np.isnan(vals[0]):
        return "-"
    sd = np.std(vals, ddof=1) if len(vals) > 1 else 0.0
    return f"{np.mean(vals):{fmt}} ± {sd:{fmt}}"


methods = ["sgbm", "wls"] + [v for v in VARIANTS if any((v, s) in best_epochs for s in SEEDS)]
names = {"sgbm": "SGBM", "wls": "SGBM+WLS", "A": "A: disp", "B": "B: disp+RGB", "C": "C: disp+RGB+cues"}

md = ["# M5 results on the validation split (20 scenes, pooled over pixels)", "",
      f"CNN rows: mean ± sample std over seeds {SEEDS} (best-by-val-D1-noc checkpoint of each run). "
      "Note: the checkpoint was selected on this same val split, so CNN numbers are slightly "
      "optimistic; the unbiased comparison is the M6 test run.", "",
      "## Overall", "", "| method | EPE noc | D1 noc (%) | EPE occ | D1 occ (%) |", "|---|---|---|---|---|"]
for m in methods:
    md.append(f"| {names[m]} | {cell(m, 'noc', 'all', 'epe', '.3f')} | {cell(m, 'noc', 'all', 'd1', '.2f')} | "
              f"{cell(m, 'occ', 'all', 'epe', '.3f')} | {cell(m, 'occ', 'all', 'd1', '.2f')} |")
md += ["", "Best epochs: " + ", ".join(f"{v} seed {s}: {e}" for (v, s), e in sorted(best_epochs.items())), ""]

md += ["## D1 (%) per region", "",
       "Regions overlap; `everything_else` = labeled pixels in none of the other five. "
       "`filled` = pixels whose SGBM value came from hole filling.", "",
       "| region | px noc / occ | " + " | ".join(f"{names[m]} noc / occ" for m in methods) + " |",
       "|---|---|" + "---|" * len(methods)]
for r in REGIONS:
    n_noc, n_occ = counts[("sgbm", "noc", r)][0], counts[("sgbm", "occ", r)][0]
    md.append(f"| {r} | {int(n_noc)} / {int(n_occ)} | " +
              " | ".join(f"{cell(m, 'noc', r, 'd1', '.2f')} / {cell(m, 'occ', r, 'd1', '.2f')}" for m in methods) + " |")

# ---------- model size and speed ----------
model = UNet(VARIANT_CHANNELS["C"]).to(mps).eval()
params = {v: count_params(UNet(VARIANT_CHANNELS[v])) for v in VARIANTS}
xs = [(torch.from_numpy(build_input(s, "C"))[None].to(mps), torch.from_numpy(s["disp_filled"])[None, None].to(mps))
      for s in val]
with torch.no_grad():
    for x, d in xs[:3]:
        refine_full_image(model, x, d)  # warm-up
    torch.mps.synchronize()
    t0 = time.perf_counter()
    for x, d in xs:
        refine_full_image(model, x, d)
    torch.mps.synchronize()
ms = 1000 * (time.perf_counter() - t0) / len(xs)
md += ["", "## Model", "",
       f"- Parameters: A {params['A']:,} · B {params['B']:,} · C {params['C']:,} (only the first conv differs)",
       f"- Size: {params['C'] * 4 / 1e6:.1f} MB as float32 weights",
       f"- Inference on MPS, full val image (pad + forward, variant C, batch 1): {ms:.0f} ms/image "
       "(plus ~28 ms CPU SGBM and ~2 ms cues to produce the inputs)"]
(REPO_ROOT / "results" / "m5_val_summary.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

# ---------- training curves ----------
def read_log(v, s):
    with open(REPO_ROOT / "results" / f"train_{v}_seed{s}.csv") as f:
        return list(csv.DictReader(f))


sgbm_d1 = metric("sgbm", "noc", "all", "d1")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for v in VARIANTS:
    logs = [read_log(v, s) for s in SEEDS if (v, s) in best_epochs]
    if not logs:
        continue
    ep = np.array([int(r["epoch"]) for r in logs[0]])
    d1 = np.array([[float(r["d1_noc"]) for r in log] for log in logs])
    loss = np.array([[float(r["train_loss"]) if r["train_loss"] else np.nan for r in log] for log in logs])
    for ax, y in ((axes[0], loss), (axes[1], d1)):
        mean = np.nanmean(y, 0)
        ax.fill_between(ep, np.nanmin(y, 0), np.nanmax(y, 0), color=COLORS[v], alpha=0.15, linewidth=0)
        ax.plot(ep, mean, color=COLORS[v], linewidth=2, label=names[v])
        ax.annotate(v, (ep[-1], mean[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=10, color="#333333")  # direct label in text ink
axes[1].axhline(sgbm_d1, color="#888888", linestyle="--", linewidth=1.5)
axes[1].annotate(f"SGBM {sgbm_d1:.2f}%", (0.3, sgbm_d1), xytext=(0, 4), textcoords="offset points",
                 fontsize=9, color="#555555")
axes[0].set(title="Training loss (smooth L1, occ px)", xlabel="epoch")
axes[1].set(title="Val D1 noc (%), epoch 0 = untrained = SGBM", xlabel="epoch")
for ax in axes:
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
fig.suptitle(f"M5 training curves: mean over seeds, band = min to max ({len(SEEDS)} seeds)", fontsize=11)
fig.tight_layout()
fig.savefig(FIG_DIR / "m5_training_curves.png", dpi=110)
plt.close(fig)

# ---------- qualitative (seed 0) ----------
# 000050 is a TEST scene: deferred to M6. 000000 / 000120 are TRAIN scenes (seen in training),
# so two val scenes are added for an honest view.
splits = load_splits()
full = CachedKitti()
models0 = {v: load_model(v, 0)[0] for v in VARIANTS if (v, 0) in best_epochs}
err_cmap = plt.get_cmap("inferno").copy()
err_cmap.set_bad("black")
for sid in ["000000", "000120", splits["val"][0], splits["val"][5]]:
    s = full[full.scene_ids.index(sid)]
    split = next(k for k in ("train", "val", "test") if sid in splits[k])
    gt, mask = s["gt_occ"], s["mask_occ"]
    panels = [("SGBM", s["disp_filled"])] + [(names[v], run_model(m, v, [s])[0]) for v, m in models0.items()]
    fig, ax = plt.subplots(3, 2, figsize=(16, 7.8))
    ax[0, 0].imshow(s["left"])
    ax[0, 0].set_title(f"Scene {sid} ({split.upper()} split" + (", seen in training)" if split == "train" else ")"))
    dcm = plt.get_cmap("magma").copy()
    dcm.set_bad("black")
    ax[0, 1].imshow(np.ma.masked_where(~mask, gt), cmap=dcm)
    ax[0, 1].set_title("GT disparity (occ)")
    for a, (title, p) in zip(ax.flat[2:], panels):
        im = a.imshow(np.ma.masked_where(~mask, np.abs(p - gt)), cmap=err_cmap, vmin=0, vmax=10)
        n, e, b = error_counts(p, gt, mask)
        a.set_title(f"{title} |error|: EPE {e / n:.2f} px, D1 {100 * b / n:.1f}% (occ)")
    fig.colorbar(im, ax=ax[1:, :], fraction=0.015, pad=0.01, label="|error| px (clipped at 10)")
    for a in ax.flat:
        a.axis("off")
    fig.savefig(FIG_DIR / f"m5_qualitative_{sid}.png", dpi=90, bbox_inches="tight")
    plt.close(fig)
print("figures written")
