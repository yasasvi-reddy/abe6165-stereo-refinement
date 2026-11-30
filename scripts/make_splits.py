"""Create splits.json ONCE: 140 train / 20 val / 40 test scenes, seed 42.

Refuses to overwrite an existing splits.json so the split can never silently change.
"""
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import SPLITS_PATH, list_scene_ids

SEED = 42

if SPLITS_PATH.exists():
    sys.exit(f"{SPLITS_PATH} already exists; not regenerating.")

ids = list_scene_ids()
assert len(ids) == 200, f"expected 200 scenes, found {len(ids)}"

rng = random.Random(SEED)  # own generator, so nothing else affects the shuffle
rng.shuffle(ids)
splits = {
    "seed": SEED,
    "train": sorted(ids[:140]),
    "val": sorted(ids[140:160]),
    "test": sorted(ids[160:]),
}
with open(SPLITS_PATH, "w") as f:
    json.dump(splits, f, indent=2)
print(f"wrote {SPLITS_PATH}: " + ", ".join(f"{k}={len(splits[k])}" for k in ("train", "val", "test")))
