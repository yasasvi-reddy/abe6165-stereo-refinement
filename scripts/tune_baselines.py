"""Tune baseline hyperparameters on the VALIDATION split only, then freeze them.

Score = pooled D1 on non-occluded pixels over the 20 val scenes (lower is better;
ties broken by EPE). Writes:
  configs/baselines.json   chosen params (refuses to overwrite unless --overwrite)
  results/tuning_grid.md   every grid point with its scores

History: round 1 used SGBM bs {3,5,7} x UR {5,10,15} and WLS lambda {4000,8000,16000} x
sigma {0.8,1.5,2.0} (results/tuning_grid_round1.md). Two optima sat on grid edges, so
round 2 (this grid, run once with --overwrite) extends past them. No further rounds.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import (dense_prediction, make_bm, make_sgbm, run_bm, run_sgbm_left,
                           run_sgbm_right, run_wls)
from src.data import REPO_ROOT, KittiStereo
from src.metrics import error_counts

CONFIG_PATH = REPO_ROOT / "configs" / "baselines.json"
ap = argparse.ArgumentParser()
ap.add_argument("--overwrite", action="store_true", help="replace the frozen config (round 2 only)")
if CONFIG_PATH.exists() and not ap.parse_args().overwrite:
    sys.exit(f"{CONFIG_PATH} exists: params are frozen. Not re-tuning.")

val = [KittiStereo("val")[i] for i in range(20)]  # 20 scenes fit easily in memory


def score(raw_maps):
    """Pooled (EPE noc, D1 noc, mean density) for one raw left map per val scene."""
    n = err = bad = 0
    dens = []
    for s, raw in zip(val, raw_maps):
        pred, d = dense_prediction(raw)
        c = error_counts(pred, s["gt_noc"], s["mask_noc"])
        n, err, bad = n + c[0], err + c[1], bad + c[2]
        dens.append(d)
    return err / n, 100 * bad / n, float(np.mean(dens))


rows = []  # (method, params dict, epe, d1, density)

for bs in (9, 15, 21):
    m = make_bm(bs)
    rows.append(("bm", {"block_size": bs}, *score([run_bm(m, s["left"], s["right"]) for s in val])))

sgbm_left_maps = {}
for bs, ur in itertools.product((7, 9, 11), (10, 15, 20, 25)):
    m = make_sgbm(bs, ur)
    sgbm_left_maps[(bs, ur)] = [run_sgbm_left(m, s["left"], s["right"]) for s in val]
    rows.append(("sgbm", {"block_size": bs, "uniqueness_ratio": ur}, *score(sgbm_left_maps[(bs, ur)])))


def best(method):
    # sort by D1 then EPE
    return min((r for r in rows if r[0] == method), key=lambda r: (r[3], r[2]))[1]


best_bm, best_sgbm = best("bm"), best("sgbm")

# WLS on top of the best SGBM: compute its left/right maps once, then vary the filter only.
sg = make_sgbm(best_sgbm["block_size"], best_sgbm["uniqueness_ratio"])
lefts = sgbm_left_maps[(best_sgbm["block_size"], best_sgbm["uniqueness_ratio"])]
rights = [run_sgbm_right(sg, s["left"], s["right"]) for s in val]
for lam, sc in itertools.product((500, 1000, 2000, 4000), (0.4, 0.6, 0.8)):
    maps = [run_wls(sg, dl, dr, s["left"], lam, sc) for s, dl, dr in zip(val, lefts, rights)]
    rows.append(("wls", {"lambda": lam, "sigma_color": sc}, *score(maps)))

chosen = {"bm": best_bm, "sgbm": best_sgbm, "wls": best("wls"),
          "_note": "Tuned on val split (D1 noc), round 2 grid. FROZEN: M4 caches depend on these."}

# ---- report ----
lines = ["# Baseline tuning grid (val split, 20 scenes, pooled over pixels)", "",
         "| method | params | EPE noc (px) | D1 noc (%) | density | chosen |",
         "|---|---|---|---|---|---|"]
for method, p, e, d, dens in rows:
    mark = "**yes**" if p == chosen[method] else ""
    ptxt = ", ".join(f"{k}={v}" for k, v in p.items())
    lines.append(f"| {method} | {ptxt} | {e:.3f} | {d:.2f} | {dens:.3f} | {mark} |")
lines += ["", f"WLS rows use the chosen SGBM: {best_sgbm}."]
report = "\n".join(lines)
print(report)

(REPO_ROOT / "results").mkdir(exist_ok=True)
(REPO_ROOT / "results" / "tuning_grid.md").write_text(report + "\n")
CONFIG_PATH.parent.mkdir(exist_ok=True)
CONFIG_PATH.write_text(json.dumps(chosen, indent=2) + "\n")
print(f"\nWrote {CONFIG_PATH}:\n{json.dumps(chosen, indent=2)}")
