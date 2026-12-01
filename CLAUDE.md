# ABE 6165 course project: Confidence-Guided CNN Refinement of Classical Stereo Matching

The owner is a student who must understand every line. Keep the code simple, comment
non-obvious logic, and briefly explain key decisions.

## Pipeline
OpenCV SGBM disparity -> reliability cues (left-right consistency, local gradient
magnitude) -> lightweight U-Net predicting a residual correction added to SGBM.

- Ablation (cumulative inputs): (A) disparity; (B) + left image; (C) + reliability cues.
- Baselines: StereoBM, StereoSGBM, SGBM + WLS filter (cv2.ximgproc, left-image guided,
  using left and right SGBM maps).

## Dataset rules (KITTI Stereo 2015, training set only)
- Raw data is OUTSIDE the repo. Its path comes from env var `KITTI_ROOT` (REQUIRED, no default; the folder
  containing `image_2/`, `image_3/`, `disp_noc_0/`, `disp_occ_0/`). Never commit data.
- Left = `image_2`, right = `image_3`, only the `_10` frame of each scene (200 scenes).
- GT: `disp_noc_0` (non-occluded) and `disp_occ_0` (all labeled). 16-bit PNG,
  disparity = value / 256.0, value 0 = NO label.
- GT is sparse. Every loss and metric uses a valid mask (gt > 0). Unlabeled pixels must
  never count as disparity 0.
- Split by scene: 140 train / 20 val / 40 test, seed 42, stored in `splits.json`.
  Never regenerate it.

## Hardware
MacBook Pro M1, no NVIDIA GPU. SGBM on CPU; PyTorch training uses `mps` on crops.
Never assume CUDA.

## Layout
- `src/`: library code (`data.py`, `metrics.py`, `viz.py`)
- `scripts/`: runnable entry points
- `tests/`: pytest (`.venv/bin/pytest` from repo root)
- `results/`: outputs (`*.npy` git-ignored)

## Milestones
- M0 Setup: structure, pinned env, git, splits.json, this file. DONE
- M1 Data + metrics: loader, EPE/D1, viz, tests, inspect_data.py. DONE
- M2 Baselines: StereoBM, StereoSGBM, SGBM+WLS, evaluated on the test split. DONE
- M3 Reliability cues: LR consistency, gradient magnitude. DONE
- M4 Feature cache: cache/features/<scene>.npz (src/cached.py, scripts/build_cache.py). DONE
- M5 U-Net residual refinement on mps, ablation A/B/C (val only). DONE
- M5b Longer budget (40 epochs, tag _long40), val only. DONE: rule selected 40 epochs (configs/final_protocol.json)
- M6 Final test evaluation (--final, once), figures, report. DONE 2026-12-01

## Data facts (from scripts/inspect_data.py)
- Image sizes vary: (370,1224), (374,1238), (375,1242), (376,1241). Crop or pad; never assume one size.
- ~19-20% of pixels labeled per scene; top of image (sky) is never labeled; car windows often unlabeled.
- GT disparity range 4.5-230 px (mean ~35). Pick SGBM numDisparities with this in mind.

## Baselines (M2) conventions: do not change
- Params are FROZEN in `configs/baselines.json` (tuned on val, D1 noc, round 2 grid:
  BM bs=15; SGBM bs=7, UR=15; WLS lambda=500, sigma=0.4). Round 1 (results/tuning_grid_round1.md)
  had WLS lambda=4000, sigma=0.8. No further tuning rounds.
- STALE: the M2 test-split numbers (commit 07db967) used the round-1 params and are not
  valid any more; they were removed from results/. The test split is re-run ONCE in M6 with --final. Cached maps in
  `cache/<scene>_{bm_left,sgbm_left,sgbm_right,wls_left}.npy` depend on them; `cache/params.json`
  stamps which params built the cache. Never re-tune.
- `numDisparities = 128` for every matcher.
- Raw maps are int16 = disparity * 16. Divide by 16.0 only when scoring (`to_float`).
- Left-map validity: `0 < raw < 128*16`. OpenCV failures are -16; WLS also emits the int16
  extremes -32768 and +32767 where it is numerically unstable, so out-of-range = hole.
- Holes are filled identically for all methods before scoring: nearest valid to the left on
  the row, then nearest to the right, then scene median. Density is reported separately.
- Metrics are pooled over pixels across a split (sum errors / sum pixels), like KITTI.
- Test split was evaluated exactly once, in M6 (scripts/final_eval.py --final, 2026-12-01).

## Right-view disparity sign convention (needed for M3 LR consistency)
- `createRightMatcher(left_matcher).compute(right, left)` returns d_R <= 0 (raw in
  [-127*16, 0]); its failure value is -128*16 = -2048 (`RIGHT_INVALID_RAW`).
- A left pixel (x, y) with disparity d_L > 0 matches right pixel (x - d_L, y), where
  d_R(x - d_L, y) ~= -d_L(x, y). Therefore
  e_LR(x, y) = |d_L(x, y) + d_R(x - d_L(x, y), y)|   (round x - d_L to an int column).
  Verified on val scenes: median e_LR ~0.06 px, ~97% < 1 px (tests/test_baselines.py).
- The right map has no speckle filter / LR check of its own: it is invalid in exactly 128
  columns, namely column 0 and the last 127 columns (OpenCV quirk), so its density is ~0.897.

## Cues and regions (M3): frozen in configs/cues.json
- e_LR from the hole-filled left SGBM map and the right map, nearest-pixel lookup, clipped [0, 10]:
  measured -> |d_L + d_R(x - d_L)|; x - d_L < 0 (impossible) -> 10 (cap, unreliable);
  d_R invalid (right map border) -> e_LR = 0 AND lr_unknown = True ("no evidence").
  lr_unknown pixels lie in the last 128 columns (~99%) or match right column 0 (~1%).
- Texture: grey -> Gaussian sigma 1 -> Sobel magnitude -> 7x7 box mean (raw, not normalised).
  grad_log = log1p(gradient) is cached as an extra channel. tau = 9.6495 (20th pct, val noc). Never recompute.
- Regions (src/regions.py), always intersected with the GT valid mask: low_texture (grad < tau),
  boundary, left_border (cols 0..127), occluded_only (occ & ~noc), everything_else.
- Boundary: KITTI GT is UNLABELED at depth discontinuities (adjacent labeled px never differ by
  > 2 px), so boundary = labeled px with a labeled px in a 7x7 window differing by > 3 px, dilated
  by 2. It is a sparse approximation (~4.6% of labeled val px) used for secondary analysis only.

## Feature cache (M4)
- `python scripts/build_cache.py` -> cache/features/<scene>.npz (all 200 scenes, ~2 GB, ~23 s) plus
  params.json stamp; `CachedKitti(split)` refuses a cache built with other params.
- Arrays: disp_filled, disp_right (failure = -128.0), e_lr, lr_unknown, grad, grad_log, filled_mask.
- Test-scene features are model inputs only; test GT is never used until M6.

## CNN (M5): frozen setup
- src/model.py: UNet base 24, GroupNorm(8), bilinear up + conv, 1.89M params; last conv zero-init so the
  untrained net reproduces SGBM exactly. Prediction = clamp(disp_filled + delta, 0). Full images:
  reflect-pad bottom/right to a multiple of 16, crop back.
- Inputs (src/train.py build_input): A = d/128; B = A + ImageNet-standardised RGB; C = B + e_LR/10,
  lr_unknown (0/1), standardised grad_log (train-split stats in configs/normalization.json).
- configs/training.json: 14 epochs x 70 steps (4 random 256x512 crops/scene, batch 8), AdamW lr 1e-3
  (B-only LR check, near tie with 3e-4), wd 1e-4, per-step cosine, smooth L1 on gt_occ-valid px,
  no augmentation. ~15 min/run on M1 MPS; MPS runs are deterministic for a given seed.
- Best checkpoint by val D1 noc -> checkpoints/<V>_seed<N>_best.pt (gitignored). Seeds 0, 1, 2.
- Run all: `caffeinate -ims bash scripts/run_m5.sh main` (use nohup: ~2.2 h). Report: scripts/m5_report.py.

## TEST SPLIT IS CLOSED
The test split was evaluated ONCE on 2026-12-01 (M6, 40-epoch protocol); results are in
results/final_summary.md and results/test_per_scene.csv. results/test_done.json makes final_eval.py
refuse to run again. NEVER evaluate the test split again: no re-tuning, re-training or re-selection
based on test numbers. Any further experiment must be developed and reported on train/val only, and
clearly labelled as post-hoc. Re-analysing the saved per-scene test results is allowed only if it is
labelled as exploratory (as the C vs B comparison in final_summary.md is).
