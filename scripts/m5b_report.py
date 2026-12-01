"""M5b: 14 vs 40 epochs on VAL, apply the pre-registered selection rule, freeze the protocol.

Rule (fixed before any 40-epoch result, see configs/training.json): use 40 epochs iff its mean
val D1 noc is lower than the 14-epoch mean for at least 2 of 3 variants; otherwise 14.
Writes results/m5b_val_summary.md, configs/final_protocol.json and the 40-epoch curves.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cached import CachedKitti
from src.data import REPO_ROOT
from src.report import (FIG_DIR, NAMES, REGIONS, SEEDS, VARIANTS, fmt, load_model, per_scene_counts,
                        plot_curves, predict, stat)

PROTOCOLS = {"14 epochs": "", "40 epochs": "_long40"}

# 1. 14 vs 40 from the best-checkpoint val metrics stored in each checkpoint
val_metrics = {}  # (protocol, variant) -> {metric: [per-seed values]}
for pname, tag in PROTOCOLS.items():
    for v in VARIANTS:
        ck = [load_model(v, s, tag)[1] for s in SEEDS]
        val_metrics[(pname, v)] = {k: [c["val"][k] for c in ck] for k in ck[0]["val"]}
        val_metrics[(pname, v)]["best_epoch"] = [c["epoch"] for c in ck]

wins = {v: np.mean(val_metrics[("40 epochs", v)]["d1_noc"]) < np.mean(val_metrics[("14 epochs", v)]["d1_noc"])
        for v in VARIANTS}
chosen = "40 epochs" if sum(wins.values()) >= 2 else "14 epochs"
reason = (f"40-epoch mean val D1 noc is lower for {sum(wins.values())} of 3 variants "
          f"({', '.join(v for v in VARIANTS if wins[v]) or 'none'}); the rule needs >= 2, so {chosen} is used.")
(REPO_ROOT / "configs" / "final_protocol.json").write_text(json.dumps(
    {"protocol": chosen, "tag": PROTOCOLS[chosen], "reason": reason,
     "_note": "Chosen by the pre-registered M5b rule on val. FROZEN for M6."}, indent=2) + "\n")

md = ["# M5b: training budget, 14 vs 40 epochs (validation split)", "",
      "Everything identical except the epoch count (cosine schedule over the full run). "
      "mean ± sample std over seeds 0-2, best-by-val-D1-noc checkpoint of each run.", "",
      "| variant | epochs | EPE noc | D1 noc (%) | EPE occ | D1 occ (%) | best epochs |",
      "|---|---|---|---|---|---|---|"]
for v in VARIANTS:
    for pname in PROTOCOLS:
        m = val_metrics[(pname, v)]
        ms = lambda k, f: fmt(np.mean(m[k]), np.std(m[k], ddof=1), f)
        md.append(f"| {NAMES[v]} | {pname.split()[0]} | {ms('epe_noc', '.3f')} | {ms('d1_noc', '.2f')} | "
                  f"{ms('epe_occ', '.3f')} | {ms('d1_occ', '.2f')} | {m['best_epoch']} |")
md += ["", "SGBM on val: EPE noc 1.687, D1 noc 9.61, EPE occ 1.830, D1 occ 10.62.", "",
       "## Selection rule (fixed before the 40-epoch runs)", "",
       "Use 40 epochs iff its mean val D1 noc beats the 14-epoch mean for at least 2 of the 3 variants.", "",
       f"**Selected: {chosen}.** {reason}", ""]

# 2. region table for the chosen protocol
tag = PROTOCOLS[chosen]
cached = CachedKitti("val")
val = [cached[i] for i in range(len(cached))]
preds = {"sgbm": [s["disp_filled"] for s in val]}
for v in VARIANTS:
    for s in SEEDS:
        preds[f"{v}{s}"] = predict(load_model(v, s, tag)[0], v, val)
counts = per_scene_counts(val, preds)
md += [f"## D1 (%) per region, val, {chosen}", "",
       "| region | SGBM noc / occ | " + " | ".join(f"{NAMES[v]} noc / occ" for v in VARIANTS) + " |",
       "|---|---|" + "---|" * len(VARIANTS)]
for r in REGIONS:
    cells = [" / ".join(fmt(*stat(counts, m, lab, r, "d1")) for lab in ("noc", "occ")) for m in ["sgbm"] + VARIANTS]
    md.append(f"| {r} | " + " | ".join(cells) + " |")
md += ["", "Training curves (40 epochs): results/figures/m5b_training_curves_long40.png"]
(REPO_ROOT / "results" / "m5b_val_summary.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

plot_curves("_long40", 9.614, FIG_DIR / "m5b_training_curves_long40.png",
            "M5b training curves, 40 epochs: mean over seeds, band = min to max (3 seeds)")
