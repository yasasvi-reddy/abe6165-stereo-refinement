# Final test results (KITTI 2015, 40 test scenes, evaluated once, 40 epochs protocol)

Pooled over pixels. CNN rows: mean ± sample std over seeds 0-2 (best-by-val checkpoint per run).

## Overall

| method | EPE noc | D1 noc (%) | EPE occ | D1 occ (%) |
|---|---|---|---|---|
| BM | 4.347 | 16.16 | 4.407 | 16.86 |
| SGBM | 1.587 | 8.15 | 1.647 | 8.89 |
| SGBM+WLS | 1.991 | 10.03 | 2.045 | 10.80 |
| A: disp | 1.168 ± 0.012 | 6.22 ± 0.16 | 1.230 ± 0.012 | 6.95 ± 0.16 |
| B: disp+RGB | 1.215 ± 0.033 | 6.62 ± 0.28 | 1.276 ± 0.032 | 7.34 ± 0.27 |
| C: disp+RGB+cues | 1.167 ± 0.003 | 6.26 ± 0.13 | 1.228 ± 0.005 | 6.91 ± 0.18 |

## D1 (%) per region (noc / occ)

Regions overlap; `everything_else` = labeled pixels in none of the other five.

| region | labeled px noc / occ | BM | SGBM | SGBM+WLS | A: disp | B: disp+RGB | C: disp+RGB+cues |
|---|---|---|---|---|---|---|---|
| low_texture | 826046 / 840971 | 25.20 / 25.88 | 12.75 / 13.41 | 17.26 / 18.01 | 10.04 ± 0.41 / 10.75 ± 0.41 | 10.26 ± 0.64 / 10.96 ± 0.61 | 9.96 ± 0.19 / 10.62 ± 0.15 |
| boundary | 201806 / 205324 | 36.18 / 36.56 | 24.97 / 25.52 | 30.60 / 31.12 | 22.29 ± 0.40 / 22.84 ± 0.39 | 23.13 ± 0.50 / 23.64 ± 0.50 | 22.89 ± 0.30 / 23.42 ± 0.32 |
| left_border | 221629 / 283102 | 40.68 / 45.11 | 36.95 / 40.82 | 40.07 / 44.16 | 31.77 ± 0.48 / 36.32 ± 0.48 | 31.45 ± 0.30 / 36.00 ± 0.19 | 24.23 ± 0.99 / 29.41 ± 1.50 |
| occluded_only | 0 / 61473 | - / 61.06 | - / 54.77 | - / 58.91 | - / 52.69 ± 0.51 | - / 52.40 ± 0.23 | - / 48.06 ± 3.59 |
| filled | 558803 / 620276 | 41.99 / 43.88 | 34.96 / 36.93 | 40.26 / 42.11 | 27.83 ± 0.67 / 30.29 ± 0.62 | 29.07 ± 1.29 / 31.38 ± 1.14 | 26.23 ± 0.69 / 28.39 ± 0.95 |
| everything_else | 2534379 / 2534379 | 9.24 / 9.24 | 2.50 / 2.50 | 3.31 / 3.31 | 1.51 ± 0.04 / 1.51 ± 0.04 | 1.80 ± 0.07 / 1.80 ± 0.07 | 1.85 ± 0.06 / 1.85 ± 0.06 |
| all | 3848971 / 3910444 | 16.16 / 16.86 | 8.15 / 8.89 | 10.03 / 10.80 | 6.22 ± 0.16 / 6.95 ± 0.16 | 6.62 ± 0.28 / 7.34 ± 0.27 | 6.26 ± 0.13 / 6.91 ± 0.18 |

## Paired comparison over the 40 test scenes (per-scene D1 noc, percentage points)

Mean of per-scene differences (scene-averaged, so it differs slightly from the pooled numbers), 95% bootstrap CI from 10000 resamples of scenes. Negative = first method better.

| comparison | mean diff | 95% CI | scenes where first is better | CI excludes 0? |
|---|---|---|---|---|
| A: disp vs SGBM | -1.90 | [-2.30, -1.54] | 40/40 | yes |
| C: disp+RGB+cues vs A: disp | -0.02 | [-0.35, +0.26] | 22/40 | no |
| B: disp+RGB vs A: disp | +0.38 | [+0.21, +0.54] | 4/40 | yes |
| B: disp+RGB vs SGBM | -1.53 | [-1.83, -1.26] | 40/40 | yes |
| C: disp+RGB+cues vs SGBM | -1.93 | [-2.32, -1.58] | 40/40 | yes |

## Failure analysis: C: disp+RGB+cues (best variant on val) vs SGBM

Five test scenes with the largest per-scene D1 noc increase (best variant minus SGBM). The best variant on val was C (6.82 vs A 6.87, a near tie). **C beats SGBM on all 40 test scenes**, so these are the least-improved scenes, not scenes where the CNN made things worse. Figures: `results/figures/final_scene_<id>.png` (plus 000050), seed-0 predictions.

| scene | SGBM D1 noc | best-variant D1 noc | change | notes |
|---|---|---|---|---|
| 000008 | 3.19 | 3.09 | -0.09 | Suburban intersection; SGBM already good (3.2%). Residual errors on a distant car body and on tree/hedge edges at the right; little left to fix. |
| 000108 | 5.48 | 5.36 | -0.12 | Tree-lined street with a railway. Dominant error: a dense hedge/tree block at the left image border, wrong in SGBM and in every CNN; C slightly worse than A there. |
| 000107 | 4.70 | 4.34 | -0.36 | Same street as 000108 (neighbouring sequence). Same left-border hedge block stays wrong; thin poles and tree trunks also keep errors. |
| 000023 | 9.30 | 8.86 | -0.45 | White van beside a long guard rail. Errors on the rail (thin, repetitive structure) and on the van's bright roof edge persist in all variants. |
| 000086 | 17.42 | 16.83 | -0.59 | Hardest test scene (SGBM 17.4%): a large overexposed, textureless white wall very close on the right and a reflective car door. All methods stay wrong over large areas. |

## Model size and runtime per test image (M1 MacBook Pro)

- Parameters: A 1,885,009 · B 1,885,657 · C 1,886,305; 7.5 MB as float32

| method | input prep on CPU (ms) | CNN on MPS (ms) | total (ms) |
|---|---|---|---|
| A: disp | 37 | 84 | 121 |
| B: disp+RGB | 37 | 97 | 134 |
| C: disp+RGB+cues | 71 | 106 | 177 |

Input prep: A/B = left SGBM + hole fill; C = left and right SGBM + fill + e_LR + gradient. Baseline runtimes are in results/baselines_summary.md.

## Reading

**Setup.** Protocol selected on val by the pre-registered rule: 40 epochs (3/3 variants better than at
14). Checkpoints, learning rate and all thresholds were chosen on train/val only; the test split was
evaluated once. Figures: `results/figures/final_d1_bar.png`, `results/figures/final_regions_bar.png`.

**Does the CNN refinement help at all?** Yes, clearly. Every variant lowers D1 noc from 8.15% (SGBM)
to 6.2-6.6% (about 19-24% fewer bad pixels) and EPE from 1.59 to about 1.17-1.22 px. The per-scene
improvement over SGBM is larger than its uncertainty for A, B and C, and each variant beats SGBM on
all 40 test scenes. The classical edge-aware WLS filter makes SGBM worse (10.03%).

**Does image context help (B vs A)?** No, not in this setup. Adding the left RGB image to the
disparity made results slightly but reliably worse: +0.38 points D1 noc per scene, CI [+0.21, +0.54],
A better on 36/40 scenes. With 140 training scenes the network apparently cannot turn raw appearance
into better corrections and spends capacity on it instead.

**Do the reliability cues help?** It depends on the baseline you compare to.
- Given the image (C vs B, the cumulative ablation step; post-hoc paired test computed from the saved
  per-scene results): yes, -0.40 points, CI [-0.66, -0.16], C better on 29/40 scenes.
- Versus the disparity-only model (C vs A): no overall difference, -0.02 points, CI [-0.35, +0.26].
- The cues change *where* errors are made. C is much better than A at the left image border
  (24.2% vs 31.8% D1 noc), on hole-filled pixels (26.2% vs 27.8%) and on occluded pixels (48.1% vs
  52.7% D1 occ), exactly where the left-right check carries information ("no match possible",
  "inconsistent"). It is worse on ordinary well-matched pixels (`everything_else`: 1.85% vs 1.51%).
  The two effects cancel in the overall number.

**Where does it fail?** The CNN only corrects SGBM locally. When SGBM is wrong over a large area,
all variants stay wrong: large overexposed or textureless surfaces (000086), dense vegetation at the
left border (000107, 000108), thin repetitive structures such as guard rails (000023), and reflective
car surfaces. Depth boundaries improve only a little (25.0% -> 22.3-23.1%).

**Limitations.**
- Only 40 test scenes from one dataset (KITTI 2015, German roads in daylight). Nothing here shows the
  method transfers to other scenes or cameras, e.g. agricultural fields.
- GT is sparse LiDAR (about 20% of pixels, none in the sky or at depth discontinuities). The
  boundary region is a sparse approximation and region results should be read as indicative.
- Checkpoints (best epoch) and the 40-epoch protocol were selected on the same 20-scene val split.
  The test numbers are unbiased, but the choice between protocols is based on 20 scenes only.
- 3 seeds per variant. At 40 epochs the seed-to-seed spread (std 0.1-0.3 points on test) is not
  small compared with the A/B/C differences. The bootstrap CIs cover scene variability only, not
  seed variability.
- The training budget is limited (40 epochs, about 37 min per run); best epochs were still near
  the end, so longer training might change the ranking again.
- The C vs B comparison was not in the planned set of comparisons; treat it as exploratory.

