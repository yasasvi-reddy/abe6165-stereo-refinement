# M5 results on the validation split (20 scenes, pooled over pixels)

CNN rows: mean ± sample std over seeds [0, 1, 2] (best-by-val-D1-noc checkpoint of each run). Note: the checkpoint was selected on this same val split, so CNN numbers are slightly optimistic; the unbiased comparison is the M6 test run.

## Overall

| method | EPE noc | D1 noc (%) | EPE occ | D1 occ (%) |
|---|---|---|---|---|
| SGBM | 1.687 | 9.61 | 1.830 | 10.62 |
| SGBM+WLS | 2.121 | 11.94 | 2.261 | 12.96 |
| A: disp | 1.291 ± 0.001 | 7.85 ± 0.05 | 1.412 ± 0.003 | 8.85 ± 0.05 |
| B: disp+RGB | 1.525 ± 0.071 | 8.70 ± 0.19 | 1.664 ± 0.075 | 9.68 ± 0.18 |
| C: disp+RGB+cues | 1.433 ± 0.052 | 8.14 ± 0.21 | 1.561 ± 0.060 | 9.07 ± 0.28 |

Best epochs: A seed 0: 13, A seed 1: 14, A seed 2: 14, B seed 0: 14, B seed 1: 13, B seed 2: 10, C seed 0: 14, C seed 1: 13, C seed 2: 13

## D1 (%) per region

Regions overlap; `everything_else` = labeled pixels in none of the other five. `filled` = pixels whose SGBM value came from hole filling.

| region | px noc / occ | SGBM noc / occ | SGBM+WLS noc / occ | A: disp noc / occ | B: disp+RGB noc / occ | C: disp+RGB+cues noc / occ |
|---|---|---|---|---|---|---|
| low_texture | 352359 / 363148 | 12.41 / 14.22 | 17.40 / 19.18 | 10.09 ± 0.12 / 11.93 ± 0.13 | 11.18 ± 0.38 / 12.94 ± 0.39 | 10.58 ± 0.20 / 12.39 ± 0.21 |
| boundary | 81426 / 83161 | 23.95 / 24.43 | 32.04 / 32.53 | 22.05 ± 0.24 / 22.57 ± 0.25 | 22.90 ± 0.14 / 23.38 ± 0.12 | 22.62 ± 0.14 / 23.05 ± 0.15 |
| left_border | 106601 / 144913 | 33.77 / 39.84 | 37.09 / 43.15 | 29.60 ± 0.53 / 36.29 ± 0.40 | 30.39 ± 0.54 / 36.77 ± 0.64 | 25.39 ± 1.43 / 32.36 ± 2.03 |
| occluded_only | 0 / 38312 | - / 56.71 | - / 60.03 | - / 54.91 ± 0.04 | - / 54.54 ± 1.09 | - / 51.75 ± 3.76 |
| filled | 267372 / 305684 | 36.94 / 39.42 | 40.29 / 42.76 | 30.65 ± 0.40 / 33.69 ± 0.35 | 34.17 ± 0.76 / 36.72 ± 0.71 | 30.77 ± 1.21 / 33.40 ± 1.53 |
| everything_else | 1161327 / 1161327 | 3.92 / 3.92 | 5.38 / 5.38 | 3.07 ± 0.02 / 3.07 ± 0.02 | 3.42 ± 0.07 / 3.42 ± 0.07 | 3.38 ± 0.03 / 3.38 ± 0.03 |
| all | 1761775 / 1800087 | 9.61 / 10.62 | 11.94 / 12.96 | 7.85 ± 0.05 / 8.85 ± 0.05 | 8.70 ± 0.19 / 9.68 ± 0.18 | 8.14 ± 0.21 / 9.07 ± 0.28 |

## Model

- Parameters: A 1,885,009 · B 1,885,657 · C 1,886,305 (only the first conv differs)
- Size: 7.5 MB as float32 weights
- Inference on MPS, full val image (pad + forward, variant C, batch 1): 81 ms/image (plus ~28 ms CPU SGBM and ~2 ms cues to produce the inputs)
