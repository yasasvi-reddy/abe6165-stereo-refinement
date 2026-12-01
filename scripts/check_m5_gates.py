"""M5 gates, run before any real training:
  1. MPS forward pass matches CPU (random non-zero last layer so the output is non-trivial)
  2. zero-init: untrained A/B/C on full val images equal SGBM (EPE 1.687, D1 9.61 noc)
  3. overfit one fixed batch for 300 steps: loss must fall to near zero
  4. time one training epoch (variant C, largest input) to choose the epoch count
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model import VARIANT_CHANNELS, UNet, refine, refine_full_image
from src.train import (epoch_crops, make_batch, masked_smooth_l1, pooled_metrics, predict_full,
                       prepare_eval, preload)

mps = torch.device("mps")
train_store, val_store = preload("train"), preload("val")

# 1. MPS vs CPU
torch.manual_seed(0)
model = UNet(7)
torch.nn.init.normal_(model.out.weight, std=0.1)  # make delta non-zero for a meaningful comparison
model.eval()
x, d = prepare_eval(val_store[:1], "C")[0]
with torch.no_grad():
    cpu = refine_full_image(model, x, d)
    gpu = refine_full_image(model.to(mps), x.to(mps), d.to(mps)).cpu()
delta_cpu = (cpu - d).abs()
print(f"[1] MPS vs CPU, full val image: max |diff| {(cpu - gpu).abs().max():.2e} px, "
      f"mean |diff| {(cpu - gpu).abs().mean():.2e} px (delta magnitude mean {delta_cpu.mean():.3f} px)")

# 2. zero-init equals SGBM
sgbm = pooled_metrics(val_store, [s["disp_filled"] for s in val_store])
print(f"[2] SGBM (filled) val: {sgbm}")
for v in "ABC":
    torch.manual_seed(0)
    m = pooled_metrics(val_store, predict_full(UNet(VARIANT_CHANNELS[v]).to(mps), prepare_eval(val_store, v), mps))
    same = all(abs(m[k] - sgbm[k]) < 1e-9 for k in m)
    print(f"    untrained {v}: {m}  identical to SGBM: {same}")

# 3. overfit one fixed batch
torch.manual_seed(0)
rng = np.random.default_rng(0)
model = UNet(VARIANT_CHANNELS["C"]).to(mps)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
batch = make_batch(train_store, epoch_crops(train_store, 1, rng)[:8], "C", mps)
x, d, gt, msk = batch
print(f"[3] overfit: batch has {int(msk.sum())} labeled px")
for step in range(301):
    model.train()
    loss = masked_smooth_l1(refine(model, x, d), gt, msk)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 50 == 0:
        with torch.no_grad():
            err = (refine(model, x, d) - gt).abs()[msk]
        print(f"    step {step:3d}  loss {loss.item():.4f}  EPE {err.mean().item():.3f} px")

# 4. one epoch timing (4 crops per scene -> 560 crops -> 70 steps of batch 8) + full val eval
torch.manual_seed(0)
model = UNet(VARIANT_CHANNELS["C"]).to(mps)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
crops = epoch_crops(train_store, 4, np.random.default_rng(0))
t0 = time.perf_counter()
for b in range(len(crops) // 8):
    model.train()
    x, d, gt, msk = make_batch(train_store, crops[b * 8:(b + 1) * 8], "C", mps)
    loss = masked_smooth_l1(refine(model, x, d), gt, msk)
    opt.zero_grad()
    loss.backward()
    opt.step()
torch.mps.synchronize()
t_train = time.perf_counter() - t0
t0 = time.perf_counter()
pooled_metrics(val_store, predict_full(model, prepare_eval(val_store, "C"), mps))
t_val = time.perf_counter() - t0
print(f"[4] one epoch ({len(crops) // 8} steps): train {t_train:.1f} s + val eval {t_val:.1f} s")
