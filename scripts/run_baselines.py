"""Evaluate BM, SGBM and SGBM+WLS on one split with the FROZEN params.

  python scripts/run_baselines.py --split train
  python scripts/run_baselines.py --split test --final     # only once, at the very end

Outputs:
  cache/<scene>_{bm_left,sgbm_left,sgbm_right,wls_left}.npy   raw int16 (disp * 16)
  results/baselines_per_scene.csv   one row per (split, scene, method, label set)
  results/baselines_summary.md      pooled EPE / D1 for every split run so far
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.baselines import dense_prediction, run_all
from src.data import REPO_ROOT, KittiStereo
from src.metrics import error_counts

CONFIG_PATH = REPO_ROOT / "configs" / "baselines.json"
CACHE_DIR = REPO_ROOT / "cache"
CSV_PATH = REPO_ROOT / "results" / "baselines_per_scene.csv"
SUMMARY_PATH = REPO_ROOT / "results" / "baselines_summary.md"
METHODS = {"bm": "bm_left", "sgbm": "sgbm_left", "wls": "wls_left"}  # method -> raw map
FIELDS = ["split", "scene_id", "method", "labels", "n_valid", "sum_abs_err", "n_bad",
          "density", "runtime_ms"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--final", action="store_true", help="required to evaluate the test split")
    args = ap.parse_args(argv)
    if args.split == "test" and not args.final:
        ap.error("refusing to evaluate the test split without --final")
    return args


def check_cache_params(params):
    """Cached maps are only meaningful for one parameter set; refuse to mix."""
    CACHE_DIR.mkdir(exist_ok=True)
    stamp = CACHE_DIR / "params.json"
    if stamp.exists() and json.loads(stamp.read_text()) != params:
        sys.exit(f"{stamp} differs from {CONFIG_PATH}; cache was built with other params.")
    stamp.write_text(json.dumps(params, indent=2))


def evaluate(split, params):
    ds = KittiStereo(split)
    rows = []
    for i in range(len(ds)):
        s = ds[i]
        raw, ms = run_all(s["left"], s["right"], params)
        for key, arr in raw.items():
            np.save(CACHE_DIR / f"{s['scene_id']}_{key}.npy", arr)
        for method, key in METHODS.items():
            pred, density = dense_prediction(raw[key])
            for labels in ("noc", "occ"):
                n, err, bad = error_counts(pred, s[f"gt_{labels}"], s[f"mask_{labels}"])
                rows.append({"split": split, "scene_id": s["scene_id"], "method": method,
                             "labels": labels, "n_valid": n, "sum_abs_err": round(err, 3),
                             "n_bad": bad, "density": round(density, 5),
                             "runtime_ms": round(ms[method], 2)})
        print(f"\r{split}: {i + 1}/{len(ds)}", end="", flush=True)
    print()
    return rows


def write_csv(new_rows, split):
    """Replace this split's rows in the CSV, keep other splits."""
    old = []
    if CSV_PATH.exists():
        with open(CSV_PATH) as f:
            old = [r for r in csv.DictReader(f) if r["split"] != split]
    with open(CSV_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(old + new_rows)


def write_summary():
    """Pooled metrics: sum of errors / sum of pixels over the whole split (official KITTI style).
    Density and runtime are means over scenes."""
    with open(CSV_PATH) as f:
        rows = list(csv.DictReader(f))
    lines = ["# Classical baselines (KITTI 2015, pooled over pixels)", "",
             f"Params: `{json.loads(CONFIG_PATH.read_text())}`  ",
             "Holes filled (left neighbour, then right, then scene median) before scoring. "
             "Density = fraction of pixels the matcher itself predicted. "
             f"Runtime: CPU, OpenCV with {cv2.getNumThreads()} threads; WLS time includes "
             "its left and right SGBM passes.", ""]
    for split in ("train", "val", "test"):
        sr = [r for r in rows if r["split"] == split]
        if not sr:
            continue
        n_scenes = len({r["scene_id"] for r in sr})
        lines += [f"## {split} ({n_scenes} scenes)", "",
                  "| method | EPE noc (px) | D1 noc (%) | EPE occ (px) | D1 occ (%) | density | ms/image |",
                  "|---|---|---|---|---|---|---|"]
        for method in METHODS:
            cells = []
            for labels in ("noc", "occ"):
                mr = [r for r in sr if r["method"] == method and r["labels"] == labels]
                n = sum(int(r["n_valid"]) for r in mr)
                cells += [f"{sum(float(r['sum_abs_err']) for r in mr) / n:.3f}",
                          f"{100 * sum(int(r['n_bad']) for r in mr) / n:.2f}"]
            mr = [r for r in sr if r["method"] == method and r["labels"] == "noc"]
            dens = np.mean([float(r["density"]) for r in mr])
            ms = np.mean([float(r["runtime_ms"]) for r in mr])
            lines.append(f"| {method} | " + " | ".join(cells) + f" | {dens:.3f} | {ms:.0f} |")
        lines.append("")
    SUMMARY_PATH.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    args = parse_args()
    params = json.loads(CONFIG_PATH.read_text())  # always the frozen params
    params.pop("_note", None)
    check_cache_params(params)
    write_csv(evaluate(args.split, params), args.split)
    write_summary()
