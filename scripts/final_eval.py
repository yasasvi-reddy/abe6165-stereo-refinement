"""M6: the ONE evaluation on the test split.

  python scripts/final_eval.py --final

Refuses to run without --final, and refuses if results/test_done.json exists (written
before any test data is touched, so the test split can only be evaluated once). If the
script crashes midway, inspect the error before deleting that file to finish the run.
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import dense_prediction, make_sgbm, run_sgbm_left
from src.cached import CachedKitti, compute_features, current_params
from src.data import REPO_ROOT, KittiStereo
from src.model import count_params, UNet, VARIANT_CHANNELS
from src.report import (COLORS, FIG_DIR, MPS, NAMES, REGIONS, SEEDS, VARIANTS, fmt, load_model,
                        per_scene_counts, plot_qualitative, pooled, predict, stat)
from src.train import pooled_metrics, prepare_eval, predict_full, preload

RESULTS = REPO_ROOT / "results"
MARKER = RESULTS / "test_done.json"

ap = argparse.ArgumentParser()
ap.add_argument("--final", action="store_true")
if not ap.parse_args().final:
    sys.exit("refusing to evaluate the test split without --final")
if MARKER.exists():
    sys.exit(f"{MARKER} exists: the test split has already been evaluated. Never run it again.")

protocol = json.loads((REPO_ROOT / "configs" / "final_protocol.json").read_text())
TAG = protocol["tag"]

# ---------- 1. pre-flight checks (validation data only; no test GT touched) ----------
print("pre-flight checks ...")
problems = []
for v in VARIANTS:
    for s in SEEDS:
        if not (REPO_ROOT / "checkpoints" / f"{v}_seed{s}{TAG}_best.pt").exists():
            problems.append(f"missing checkpoint {v}_seed{s}{TAG}")
CachedKitti("test")  # raises if the feature cache was built with other params
bl = json.loads((REPO_ROOT / "configs" / "baselines.json").read_text())
bl.pop("_note", None)
if json.loads((REPO_ROOT / "cache" / "params.json").read_text()) != bl:
    problems.append("cache/params.json does not match configs/baselines.json")
if not problems:  # a reloaded checkpoint must reproduce its stored val score
    val_store = preload("val")
    model, ck = load_model("A", 0, TAG)
    m = pooled_metrics(val_store, predict_full(model, prepare_eval(val_store, "A"), MPS))
    if abs(m["d1_noc"] - ck["val"]["d1_noc"]) > 1e-6:
        problems.append(f"A seed 0 val D1 {m['d1_noc']} != stored {ck['val']['d1_noc']}")
    print(f"  reload check: A seed 0 val D1 noc {m['d1_noc']:.4f} (stored {ck['val']['d1_noc']:.4f})")
if problems:
    sys.exit("PRE-FLIGHT FAILED, test split NOT touched:\n  " + "\n  ".join(problems))
print("  all checks passed")

MARKER.write_text(json.dumps({"started": datetime.now().isoformat(timespec="seconds"),
                              "protocol": protocol}, indent=2) + "\n")

# ---------- 2. baselines through the same code path as M2 ----------
subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "run_baselines.py"), "--split", "test", "--final"],
               check=True, stdout=subprocess.DEVNULL)

# ---------- 3. predictions on test ----------
ds = CachedKitti("test")
test = [ds[i] for i in range(len(ds))]
sids = [s["scene_id"] for s in test]
preds = {"sgbm": [s["disp_filled"] for s in test]}
for name in ("bm", "wls"):
    preds[name] = [dense_prediction(np.load(REPO_ROOT / "cache" / f"{sid}_{name}_left.npy"))[0] for sid in sids]
for v in VARIANTS:
    for s in SEEDS:
        preds[f"{v}{s}"] = predict(load_model(v, s, TAG)[0], v, test)
counts = per_scene_counts(test, preds)
with open(RESULTS / "test_per_scene.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "scene_id", "labels", "region", "n_valid", "sum_abs_err", "n_bad"])
    for (m, sid, lab, r), (n, e, b) in sorted(counts.items()):
        w.writerow([m, sid, lab, r, n, round(e, 3), b])

METHODS = ["bm", "sgbm", "wls"] + VARIANTS
md = [f"# Final test results (KITTI 2015, 40 test scenes, evaluated once, {protocol['protocol']} protocol)", "",
      "Pooled over pixels. CNN rows: mean ± sample std over seeds 0-2 (best-by-val checkpoint per run).", "",
      "## Overall", "", "| method | EPE noc | D1 noc (%) | EPE occ | D1 occ (%) |", "|---|---|---|---|---|"]
for m in METHODS:
    md.append(f"| {NAMES[m]} | " + " | ".join(fmt(*stat(counts, m, lab, "all", k), f)
              for lab in ("noc", "occ") for k, f in (("epe", ".3f"), ("d1", ".2f"))) + " |")

# ---------- 4. regions ----------
md += ["", "## D1 (%) per region (noc / occ)", "",
       "Regions overlap; `everything_else` = labeled pixels in none of the other five.", "",
       "| region | labeled px noc / occ | " + " | ".join(NAMES[m] for m in METHODS) + " |",
       "|---|---|" + "---|" * len(METHODS)]
for r in REGIONS:
    n = [int(sum(c[0] for (m, _, l, rr), c in counts.items() if m == "sgbm" and l == lab and rr == r))
         for lab in ("noc", "occ")]
    md.append(f"| {r} | {n[0]} / {n[1]} | " + " | ".join(
        " / ".join(fmt(*stat(counts, m, lab, r, "d1")) for lab in ("noc", "occ")) for m in METHODS) + " |")


# ---------- 5. paired comparison over scenes (D1 noc per scene) ----------
def scene_d1(method):
    """Per-scene D1 noc; for a CNN variant, the mean over seeds of each scene's D1."""
    members = [f"{method}{s}" for s in SEEDS] if method in VARIANTS else [method]
    return np.array([np.mean([100 * counts[(m, sid, "noc", "all")][2] / counts[(m, sid, "noc", "all")][0]
                              for m in members]) for sid in sids])


rng = np.random.default_rng(0)
boot_idx = rng.integers(0, len(sids), size=(10000, len(sids)))  # same resamples for every comparison
md += ["", "## Paired comparison over the 40 test scenes (per-scene D1 noc, percentage points)", "",
       "Mean of per-scene differences (scene-averaged, so it differs slightly from the pooled numbers), "
       "95% bootstrap CI from 10000 resamples of scenes. Negative = first method better.", "",
       "| comparison | mean diff | 95% CI | scenes where first is better | CI excludes 0? |", "|---|---|---|---|---|"]
for a, b in (("A", "sgbm"), ("C", "A"), ("B", "A"), ("B", "sgbm"), ("C", "sgbm")):
    diff = scene_d1(a) - scene_d1(b)
    lo, hi = np.percentile(diff[boot_idx].mean(1), [2.5, 97.5])
    md.append(f"| {NAMES[a]} vs {NAMES[b]} | {diff.mean():+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
              f"{int((diff < 0).sum())}/{len(sids)} | {'yes' if lo > 0 or hi < 0 else 'no'} |")

# ---------- 6. failure analysis: best variant chosen on VAL, not test ----------
val_d1 = {v: np.mean([load_model(v, s, TAG)[1]["val"]["d1_noc"] for s in SEEDS]) for v in VARIANTS}
best = min(val_d1, key=val_d1.get)
inc = scene_d1(best) - scene_d1("sgbm")
worst = np.argsort(-inc)[:5]
md += ["", f"## Failure analysis: {NAMES[best]} (best variant on val) vs SGBM", "",
       "Five test scenes with the largest per-scene D1 noc increase (best variant minus SGBM).", "",
       "| scene | SGBM D1 noc | best-variant D1 noc | change | notes |", "|---|---|---|---|---|"]
for i in worst:
    md.append(f"| {sids[i]} | {scene_d1('sgbm')[i]:.2f} | {scene_d1(best)[i]:.2f} | {inc[i]:+.2f} | NOTE_{sids[i]} |")

for sid in [sids[i] for i in worst] + ["000050"]:
    i = sids.index(sid)
    panels = [("SGBM", preds["sgbm"][i])] + [(f"{NAMES[v]} (seed 0)", preds[f"{v}0"][i]) for v in VARIANTS]
    plot_qualitative(test[i], panels, FIG_DIR / f"final_scene_{sid}.png", f"Test scene {sid}")

# ---------- 7. runtime and model size ----------
raw_scenes = KittiStereo("test")
imgs = [(raw_scenes[i]["left"], raw_scenes[i]["right"]) for i in range(len(raw_scenes))]
params = current_params()
sg = make_sgbm(params["sgbm"]["block_size"], params["sgbm"]["uniqueness_ratio"])


def mean_ms(fn, items):
    t0 = time.perf_counter()
    for it in items:
        fn(it)
    return 1000 * (time.perf_counter() - t0) / len(items)


t_ab_inputs = mean_ms(lambda lr: dense_prediction(run_sgbm_left(sg, *lr)), imgs)  # SGBM left + fill
t_c_inputs = mean_ms(lambda lr: compute_features(*lr, params), imgs)            # + right SGBM + cues
cnn_ms = {}
for v in VARIANTS:
    model = load_model(v, 0, TAG)[0]
    predict(model, v, test[:3])  # warm-up
    torch.mps.synchronize()
    t0 = time.perf_counter()
    predict(model, v, test)  # includes host->MPS copy, padding, forward, copy back
    cnn_ms[v] = 1000 * (time.perf_counter() - t0) / len(test)
n_params = {v: count_params(UNet(VARIANT_CHANNELS[v])) for v in VARIANTS}
md += ["", "## Model size and runtime per test image (M1 MacBook Pro)", "",
       f"- Parameters: A {n_params['A']:,} · B {n_params['B']:,} · C {n_params['C']:,}; "
       f"{n_params['C'] * 4 / 1e6:.1f} MB as float32", "",
       "| method | input prep on CPU (ms) | CNN on MPS (ms) | total (ms) |", "|---|---|---|---|"]
for v in VARIANTS:
    prep = t_c_inputs if v == "C" else t_ab_inputs
    md.append(f"| {NAMES[v]} | {prep:.0f} | {cnn_ms[v]:.0f} | {prep + cnn_ms[v]:.0f} |")
md += ["", "Input prep: A/B = left SGBM + hole fill; C = left and right SGBM + fill + e_LR + gradient. "
       "Baseline runtimes are in results/baselines_summary.md."]

# ---------- 8. main figures ----------
fig, ax = plt.subplots(figsize=(7.5, 4.2))
plot_methods = ["sgbm", "wls"] + VARIANTS
means = [stat(counts, m, "noc", "all", "d1") for m in plot_methods]
xs = np.arange(len(plot_methods))
ax.bar(xs, [m for m, _ in means], width=0.6, color=[COLORS[m] for m in plot_methods])
cnn = [i for i, m in enumerate(plot_methods) if m in VARIANTS]  # only CNNs have a seed spread
ax.errorbar(xs[cnn], [means[i][0] for i in cnn], yerr=[means[i][1] for i in cnn], fmt="none",
            ecolor="#333333", capsize=4, elinewidth=1.2)
for x, (m, s) in zip(xs, means):
    ax.annotate(f"{m:.2f}", (x, m + (0 if np.isnan(s) else s)), xytext=(0, 4), textcoords="offset points",
                ha="center", fontsize=9, color="#333333")
ax.set_xticks(xs, [NAMES[m] for m in plot_methods], fontsize=9)
ax.set_ylabel("D1 noc (%), lower is better")
ax.set_title("Test split (40 scenes): D1 on non-occluded pixels\nCNN bars: mean over 3 seeds, error bar = std")
ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG_DIR / "final_d1_bar.png", dpi=120)
plt.close(fig)

region_list = REGIONS[:-1]
fig, ax = plt.subplots(figsize=(12, 4.6))
w = 0.16
for k, m in enumerate(plot_methods):
    vals = [stat(counts, m, "occ", r, "d1") for r in region_list]
    xpos = np.arange(len(region_list)) + (k - 2) * w
    ax.bar(xpos, [v for v, _ in vals], width=w - 0.02, color=COLORS[m], label=NAMES[m])
    if m in VARIANTS:  # seed spread only exists for CNNs
        ax.errorbar(xpos, [v for v, _ in vals], yerr=[s for _, s in vals], fmt="none", ecolor="#333333",
                    capsize=2, elinewidth=0.8)
ax.set_xticks(np.arange(len(region_list)), [r.replace("_", " ") for r in region_list])
ax.set_ylabel("D1 (%) on all labeled px (occ)")
ax.set_title("Test split: D1 per region (occ labels, so occluded-only is included); lower is better\n"
             "CNN: mean over 3 seeds, error bar = std", pad=28)
ax.legend(frameon=False, ncol=5, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0))
ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(FIG_DIR / "final_regions_bar.png", dpi=120)
plt.close(fig)

md += ["", "## Reading", "", "READING_PLACEHOLDER", ""]
(RESULTS / "final_summary.md").write_text("\n".join(md) + "\n")
MARKER.write_text(json.dumps({**json.loads(MARKER.read_text()),
                              "finished": datetime.now().isoformat(timespec="seconds")}, indent=2) + "\n")
print("\n".join(md))
