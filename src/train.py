"""Training and evaluation of the residual U-Net (M5).

Fairness: variants A/B/C share everything (architecture, hyperparameters, seed, crops
and their order). The crop sequence comes from its own RNG seeded by `seed`, so it is
identical across variants. (Initial weights of the first conv necessarily differ in
shape; with the same seed the remaining layers start from different random draws too,
because the first layer consumes a different number of random numbers.)
"""
import csv
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.cached import CachedKitti
from src.data import REPO_ROOT
from src.metrics import error_counts
from src.model import VARIANT_CHANNELS, UNet, refine, refine_full_image

NORM = json.loads((REPO_ROOT / "configs" / "normalization.json").read_text())
CKPT_DIR = REPO_ROOT / "checkpoints"
CROP_H, CROP_W = 256, 512


# ---------- inputs ----------

def build_input(d, variant):
    """Stack the network input channels for any (crop of a) scene. Returns (C, H, W) float32.

    A: disparity / 128
    B: A + left RGB in [0, 1] standardised with ImageNet mean/std
    C: B + e_LR / 10, lr_unknown as 0/1, grad_log standardised with TRAIN stats
    """
    chans = [d["disp_filled"] / NORM["disp_scale"]]
    if variant in ("B", "C"):
        rgb = d["left"].astype(np.float32) / 255.0
        for c in range(3):
            chans.append((rgb[..., c] - NORM["rgb_mean"][c]) / NORM["rgb_std"][c])
    if variant == "C":
        chans.append(d["e_lr"] / NORM["e_lr_scale"])
        chans.append(d["lr_unknown"].astype(np.float32))
        chans.append((d["grad_log"] - NORM["grad_log_mean"]) / NORM["grad_log_std"])
    x = np.stack(chans).astype(np.float32)
    assert x.shape[0] == VARIANT_CHANNELS[variant]
    return x


KEEP = ["disp_filled", "left", "e_lr", "lr_unknown", "grad_log", "gt_occ", "mask_occ",
        "gt_noc", "mask_noc", "scene_id"]


def preload(split):
    """Load a split into RAM, keeping only what training/eval needs (~9 MB per scene)."""
    ds = CachedKitti(split)
    return [{k: ds[i][k] for k in KEEP} for i in range(len(ds))]


# ---------- loss ----------

def masked_smooth_l1(pred, gt, mask):
    """Smooth L1 (beta 1) averaged over labeled pixels only.

    torch.where (not multiplication) so that even inf/NaN predictions at unlabeled
    pixels cannot leak into the loss.
    """
    per_px = F.smooth_l1_loss(pred, gt, beta=1.0, reduction="none")
    per_px = torch.where(mask, per_px, torch.zeros_like(per_px))
    return per_px.sum() / mask.sum().clamp(min=1)


# ---------- crops ----------

def epoch_crops(store, crops_per_scene, rng):
    """List of (scene index, y0, x0) for one epoch, shuffled. Uses only `rng`, so the
    sequence depends on the seed and nothing else (identical for A, B, C)."""
    crops = []
    for i, s in enumerate(store):
        H, W = s["disp_filled"].shape
        for _ in range(crops_per_scene):
            crops.append((i, int(rng.integers(0, H - CROP_H + 1)), int(rng.integers(0, W - CROP_W + 1))))
    return [crops[j] for j in rng.permutation(len(crops))]


def make_batch(store, crops, variant, device):
    xs, ds, gts, ms = [], [], [], []
    for i, y0, x0 in crops:
        s = store[i]
        win = (slice(y0, y0 + CROP_H), slice(x0, x0 + CROP_W))
        xs.append(build_input({k: s[k][win] for k in ("disp_filled", "left", "e_lr", "lr_unknown", "grad_log")},
                              variant))
        ds.append(s["disp_filled"][win][None])
        gts.append(s["gt_occ"][win][None])
        ms.append(s["mask_occ"][win][None])
    to = lambda a: torch.from_numpy(np.stack(a)).to(device)
    return to(xs), to(ds), to(gts), to(ms)


# ---------- evaluation ----------

def prepare_eval(store, variant):
    """Full-image inputs for evaluation, built once per run."""
    return [(torch.from_numpy(build_input(s, variant))[None],
             torch.from_numpy(s["disp_filled"])[None, None]) for s in store]


@torch.no_grad()
def predict_full(model, prepared, device):
    model.eval()
    return [refine_full_image(model, x.to(device), d.to(device))[0, 0].cpu().numpy() for x, d in prepared]


def pooled_metrics(store, preds):
    """Pooled EPE / D1 over the split, noc and occ (same definition as M2)."""
    out = {}
    for labels in ("noc", "occ"):
        n = err = bad = 0
        for s, p in zip(store, preds):
            c = error_counts(p, s[f"gt_{labels}"], s[f"mask_{labels}"])
            n, err, bad = n + c[0], err + c[1], bad + c[2]
        out[f"epe_{labels}"], out[f"d1_{labels}"] = err / n, 100 * bad / n
    return out


# ---------- training ----------

def train(variant, seed, lr, epochs, crops_per_scene, device, train_store, val_store,
          tag="", batch_size=8, log=print):
    """Train one run. Saves the best-by-val-D1-noc checkpoint and a per-epoch CSV."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = UNet(VARIANT_CHANNELS[variant]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps_per_epoch = (len(train_store) * crops_per_scene) // batch_size  # drop the last partial batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
    val_inputs = prepare_eval(val_store, variant)

    name = f"{variant}_seed{seed}{tag}"
    CKPT_DIR.mkdir(exist_ok=True)
    csv_path = REPO_ROOT / "results" / f"train_{name}.csv"
    rows, best = [], None

    def record(epoch, train_loss, t_epoch):
        nonlocal best
        m = pooled_metrics(val_store, predict_full(model, val_inputs, device))
        row = {"epoch": epoch, "train_loss": train_loss, **{k: round(v, 4) for k, v in m.items()},
               "lr": opt.param_groups[0]["lr"], "epoch_s": round(t_epoch, 1)}
        rows.append(row)
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            w.writeheader()
            w.writerows(rows)
        if epoch > 0 and (best is None or m["d1_noc"] < best["d1_noc"]):
            best = {"epoch": epoch, **m}
            torch.save({"state_dict": model.state_dict(), "variant": variant, "seed": seed, "lr": lr,
                        "epoch": epoch, "val": m}, CKPT_DIR / f"{name}_best.pt")
        log(f"[{name}] epoch {epoch:3d}  loss {train_loss if train_loss == '' else f'{train_loss:.4f}'}  "
            f"val EPE/D1 noc {m['epe_noc']:.3f}/{m['d1_noc']:.2f}  occ {m['epe_occ']:.3f}/{m['d1_occ']:.2f}  "
            f"({t_epoch:.0f}s)")

    record(0, "", 0.0)  # untrained (zero-init) model: must equal SGBM
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        crops = epoch_crops(train_store, crops_per_scene, rng)
        losses = []
        for b in range(steps_per_epoch):
            x, d, gt, m = make_batch(train_store, crops[b * batch_size:(b + 1) * batch_size], variant, device)
            loss = masked_smooth_l1(refine(model, x, d), gt, m)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        record(epoch, float(np.mean(losses)), time.perf_counter() - t0)
    log(f"[{name}] best epoch {best['epoch']}: val D1 noc {best['d1_noc']:.2f}, EPE noc {best['epe_noc']:.3f}")
    return best
