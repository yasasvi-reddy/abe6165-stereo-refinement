# Confidence-Guided CNN Refinement of Classical Stereo Matching

ABE 6165 (Computer Vision in Agriculture) course project. A small U-Net predicts a residual
correction to OpenCV SGBM disparity on KITTI Stereo 2015, with three cumulative input variants:
(A) disparity, (B) + left image, (C) + reliability cues (left-right inconsistency, texture).
Final results: `results/final_summary.md`. Project rules and conventions: `CLAUDE.md`.

## Setup (macOS, Apple Silicon)
```bash
~/miniforge3/bin/python3.12 -m venv .venv
.venv/bin/pip install --only-binary=:all: -r requirements.txt
export KITTI_ROOT=/path/to/data_scene_flow/training   # default: ~/data/kitti/data_scene_flow/training
```
`--only-binary` matters: without it pip may try to compile OpenCV from source (~1 hour).
KITTI Stereo 2015 (`data_scene_flow`) must be downloaded separately; only `training/` is used.

## Reproduce everything, in order
Frozen artefacts are committed (`splits.json`, `configs/*.json`). The scripts that create them
refuse to overwrite, so re-running the pipeline reuses the same split, parameters and thresholds.
Run everything from the repo root with `.venv/bin/python`.

| step | command | time (M1) | output |
|---|---|---|---|
| 1. data check | `scripts/inspect_data.py` | 20 s | stats, `results/figures/scene_*.png` |
| 2. split (frozen) | `scripts/make_splits.py` | - | `splits.json` (140/20/40, seed 42) |
| 3. tune baselines on val (frozen) | `scripts/tune_baselines.py` | 15 s | `configs/baselines.json`, `results/tuning_grid*.md` |
| 4. baselines, train + val | `scripts/run_baselines.py --split train` then `--split val` | 1 min | `results/baselines_*`, `cache/*.npy` |
| 5. cue config (frozen tau) | `scripts/make_cues_config.py` | 5 s | `configs/cues.json` |
| 6. cue analysis on val | `scripts/analyze_cues.py` | 10 s | `results/cue_analysis.md`, `results/baselines_regions.md` |
| 7. feature cache | `scripts/build_cache.py` | 25 s | `cache/features/*.npz` (~2 GB) |
| 8. input normalisation (frozen) | `scripts/make_normalization.py` | 10 s | `configs/normalization.json` |
| 9. training gates | `scripts/check_m5_gates.py` | 3 min | MPS/CPU, zero-init, overfit, timing |
| 10. LR check (B only) | `caffeinate -ims bash scripts/run_m5.sh lrcheck` | 30 min | lr frozen in `configs/training.json` |
| 11. 14-epoch runs | `nohup caffeinate -ims bash scripts/run_m5.sh main &` | 2.2 h | `checkpoints/`, `results/train_*.csv` |
| 12. 40-epoch runs | `nohup caffeinate -ims bash scripts/run_m5.sh long40 &` | 5.5 h | `checkpoints/*_long40*` |
| 13. val reports | `scripts/m5_report.py`, `scripts/m5b_report.py` | 2 min | `results/m5*_val_summary.md`, `configs/final_protocol.json` |
| 14. **test, once** | `scripts/final_eval.py --final` | 5 min | `results/final_summary.md`, `results/figures/final_*` |
| tests | `.venv/bin/pytest` | 20 s | |

Step 14 has already been run. It writes `results/test_done.json` and refuses to run again:
the test split must never be evaluated a second time. Training is deterministic per seed on MPS,
so steps 10-12 reproduce the committed curves. Progress of steps 10-12: `logs/m5_progress.log`.
