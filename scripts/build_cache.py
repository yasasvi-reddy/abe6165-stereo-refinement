"""Build cache/features/<scene>.npz for all 200 scenes with the frozen params.

Computing SGBM features on test scenes is fine: they are model INPUTS needed to
evaluate later. Nothing here looks at test ground truth.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cached import FEATURE_DIR, compute_features, current_params
from src.data import KittiStereo

params = current_params()
FEATURE_DIR.mkdir(parents=True, exist_ok=True)
(FEATURE_DIR / "params.json").write_text(json.dumps(params, indent=2))

ds = KittiStereo()  # all 200 scenes
t0 = time.perf_counter()
for i in range(len(ds)):
    s = ds[i]
    feats = compute_features(s["left"], s["right"], params)
    np.savez(FEATURE_DIR / f"{s['scene_id']}.npz", **feats)  # uncompressed: fast to load
    print(f"\r{i + 1}/{len(ds)}", end="", flush=True)
elapsed = time.perf_counter() - t0

size = sum(p.stat().st_size for p in FEATURE_DIR.glob("*.npz"))
print(f"\nBuilt {len(ds)} scenes in {elapsed:.1f} s ({1000 * elapsed / len(ds):.0f} ms/scene incl. "
      f"image loading); cache size {size / 1e9:.2f} GB in {FEATURE_DIR}")
