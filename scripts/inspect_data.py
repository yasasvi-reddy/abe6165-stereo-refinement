"""Loop over all 200 scenes and print dataset statistics; save figures for 3 scenes."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import REPO_ROOT, KittiStereo
from src.viz import save_scene_figure

FIG_SCENES = ["000000", "000050", "000120"]
fig_dir = REPO_ROOT / "results" / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)

ds = KittiStereo()
sizes = set()
frac = {"noc": [], "occ": []}
gt_vals = {"noc": [], "occ": []}  # labeled values only, for global stats

for i in range(len(ds)):
    s = ds[i]
    sizes.add(s["gt_occ"].shape)
    for k in ("noc", "occ"):
        m = s[f"mask_{k}"]
        frac[k].append(m.mean())
        gt_vals[k].append(s[f"gt_{k}"][m])
    if s["scene_id"] in FIG_SCENES:
        save_scene_figure(s, fig_dir / f"scene_{s['scene_id']}.png")

print(f"Scenes: {len(ds)}")
print(f"Image sizes (H, W): {sorted(sizes)}")
hs, ws = [h for h, _ in sizes], [w for _, w in sizes]
print(f"  H range {min(hs)}-{max(hs)}, W range {min(ws)}-{max(ws)}")
for k in ("noc", "occ"):
    f = np.array(frac[k]) * 100
    v = np.concatenate(gt_vals[k])
    print(f"\n[{k}] labeled pixels per scene: mean {f.mean():.1f}%  min {f.min():.1f}%  max {f.max():.1f}%")
    print(f"[{k}] GT disparity over all labeled px: min {v.min():.2f}  max {v.max():.2f}  "
          f"mean {v.mean():.2f}  median {np.median(v):.2f}")
print(f"\nFigures saved to {fig_dir} for scenes {FIG_SCENES}")
