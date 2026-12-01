# Confidence-Guided CNN Refinement of Classical Stereo Matching

Course project for ABE 6165 (Computer Vision in Agriculture).
OpenCV SGBM disparity is refined by a small U-Net (1.9M parameters) that predicts a residual correction,
optionally guided by the left image and by reliability cues (left-right consistency, local texture).
Evaluated on KITTI Stereo 2015 with sparse LiDAR ground truth, on an M1 MacBook (CPU + Apple MPS, no CUDA).

**Research question.** Can a lightweight CNN improve a classical stereo matcher's disparity, and does it help
to give the network image context and explicit reliability cues rather than the disparity alone?

## Methods
| | input | description |
|---|---|---|
| BM | - | `cv2.StereoBM`, grayscale, block 15 |
| SGBM | - | `cv2.StereoSGBM` 3-way, block 7, uniqueness 15, 128 disparities |
| SGBM+WLS | - | edge-aware WLS filter (`cv2.ximgproc`), left-image guided, left + right SGBM maps |
| **A** | disparity (1 ch) | U-Net on the hole-filled SGBM disparity |
| **B** | A + left RGB (4 ch) | adds image context |
| **C** | B + cues (7 ch) | adds e_LR (left-right inconsistency), an "e_LR unknown" flag, log texture gradient |

Prediction = SGBM + learned residual (last layer zero-initialised, so the untrained model equals SGBM).
The variants differ only in their input channels. All hyperparameters were tuned on the validation split only.

## Headline results (test split, 40 scenes, evaluated once)
D1 = % of pixels with error > 3 px and > 5% of the true disparity (KITTI). noc = non-occluded, occ = all
labeled pixels. Pooled over pixels; CNN rows are mean ± std over 3 seeds (40-epoch protocol).

| method | EPE noc | D1 noc (%) | EPE occ | D1 occ (%) |
|---|---|---|---|---|
| BM | 4.347 | 16.16 | 4.407 | 16.86 |
| SGBM | 1.587 | 8.15 | 1.647 | 8.89 |
| SGBM+WLS | 1.991 | 10.03 | 2.045 | 10.80 |
| A: disp | 1.168 ± 0.012 | 6.22 ± 0.16 | 1.230 ± 0.012 | 6.95 ± 0.16 |
| B: disp+RGB | 1.215 ± 0.033 | 6.62 ± 0.28 | 1.276 ± 0.032 | 7.34 ± 0.27 |
| C: disp+RGB+cues | 1.167 ± 0.003 | 6.26 ± 0.13 | 1.228 ± 0.005 | 6.91 ± 0.18 |

- Every CNN variant beats SGBM on all 40 test scenes (A vs SGBM: -1.90 D1 points per scene, 95% CI [-2.30, -1.54]).
- Image context alone does not help: B is slightly but reliably worse than A (+0.38, CI [+0.21, +0.54]).
- The cues do not change the overall score vs A (-0.02, CI [-0.35, +0.26]) but strongly reduce errors at the left
  image border, on occluded and on hole-filled pixels, at a small cost on ordinary pixels.

Full tables, paired comparisons, region analysis, failure cases and limitations: [`results/final_summary.md`](results/final_summary.md).

![Test D1 per method](results/figures/final_d1_bar.png)
![Test D1 per region](results/figures/final_regions_bar.png)

## Data: KITTI Stereo 2015
1. Register and download the "stereo 2015 / flow 2015 / scene flow 2015" data set (`data_scene_flow.zip`, ~2 GB)
   from the KITTI website: <https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo>.
2. Unzip it anywhere outside this repository. Only the `training/` folder is used
   (`image_2`, `image_3`, `disp_noc_0`, `disp_occ_0`, `_10` frames, 200 scenes; test ground truth is not public).
3. Point the code at it (required, there is no default):
   ```bash
   export KITTI_ROOT=/path/to/data_scene_flow/training
   ```
The data is not part of this repository and must never be committed.

## Setup (macOS, Apple Silicon)
```bash
python3.12 -m venv .venv
.venv/bin/pip install --only-binary=:all: -r requirements.txt
```
`--only-binary=:all:` matters on macOS: without it pip may silently try to compile OpenCV from source (~1 hour).
Training uses PyTorch's `mps` device; CUDA is never assumed.

## Reproduce everything, in order
Run from the repo root with `KITTI_ROOT` set. Frozen artefacts are committed (`splits.json`, `configs/*.json`);
the scripts that create them refuse to overwrite, so a re-run reuses the same split, parameters and thresholds.
Generated arrays (`cache/`, ~2.8 GB), checkpoints and logs are git-ignored. Times are for an M1 MacBook Pro.

```bash
P=.venv/bin/python
# 1. data sanity check and the frozen 140/20/40 scene split
$P scripts/inspect_data.py
$P scripts/make_splits.py                       # no-op: splits.json is committed and frozen

# 2. classical baselines (tuned on val; configs/baselines.json is frozen)
$P scripts/tune_baselines.py                    # no-op unless the config is missing
$P scripts/run_baselines.py --split train
$P scripts/run_baselines.py --split val

# 3. reliability cues and region analysis (val; configs/cues.json is frozen)
$P scripts/make_cues_config.py                  # no-op: tau is frozen
$P scripts/analyze_cues.py

# 4. per-scene feature cache for the CNN (~25 s, ~2 GB)
$P scripts/build_cache.py
$P scripts/make_normalization.py                # no-op: normalisation is frozen

# 5. training (MPS). Gates, LR check, then 9 runs per protocol; nohup + caffeinate keep long runs alive
$P scripts/check_m5_gates.py
caffeinate -ims bash scripts/run_m5.sh lrcheck            # ~30 min (lr frozen in configs/training.json)
nohup caffeinate -ims bash scripts/run_m5.sh main &       # 14 epochs, A/B/C x 3 seeds, ~2.2 h
nohup caffeinate -ims bash scripts/run_m5.sh long40 &     # 40 epochs, A/B/C x 3 seeds, ~5.5 h
$P scripts/m5_report.py                         # val report, 14 epochs
$P scripts/m5b_report.py                        # val report, 14 vs 40; selects the protocol

# 6. final evaluation on the test split: ONCE
$P scripts/final_eval.py --final

# tests (data-dependent tests skip if KITTI_ROOT is not set)
.venv/bin/pytest
```

**The test split is evaluated exactly once.** `run_baselines.py` refuses the test split without `--final`, and
`final_eval.py` writes `results/test_done.json` before touching test data and refuses to run if it exists.
That evaluation has been done; its outputs are in `results/`. Training is deterministic per seed on MPS.

## Repository layout
- `src/`: data loader, metrics, baselines, cues, regions, feature cache, model, training, reporting
- `scripts/`: runnable steps listed above
- `tests/`: pytest suite
- `configs/`: frozen parameters (baselines, cues, normalisation, training, final protocol)
- `results/`: markdown and CSV results, figures (`results/figures/`)
- `CLAUDE.md`: detailed project rules and conventions (sign conventions, validity rules, frozen choices)

## License
Code: MIT, see [LICENSE](LICENSE). The KITTI data is **not** included and is licensed separately by its authors
(Creative Commons Attribution-NonCommercial-ShareAlike 3.0); see the KITTI website. Some figures in
`results/figures/` show KITTI images and ground truth for illustration; they remain subject to the KITTI license.

KITTI citation: Menze & Geiger, "Object Scene Flow for Autonomous Vehicles", CVPR 2015.
