# M5b: training budget, 14 vs 40 epochs (validation split)

Everything identical except the epoch count (cosine schedule over the full run). mean ± sample std over seeds 0-2, best-by-val-D1-noc checkpoint of each run.

| variant | epochs | EPE noc | D1 noc (%) | EPE occ | D1 occ (%) | best epochs |
|---|---|---|---|---|---|---|
| A: disp | 14 | 1.291 ± 0.001 | 7.85 ± 0.05 | 1.412 ± 0.003 | 8.85 ± 0.05 | [13, 14, 14] |
| A: disp | 40 | 1.143 ± 0.047 | 6.87 ± 0.50 | 1.251 ± 0.053 | 7.86 ± 0.49 | [40, 35, 32] |
| B: disp+RGB | 14 | 1.525 ± 0.071 | 8.70 ± 0.19 | 1.664 ± 0.075 | 9.68 ± 0.18 | [14, 13, 10] |
| B: disp+RGB | 40 | 1.248 ± 0.036 | 7.72 ± 0.34 | 1.358 ± 0.033 | 8.69 ± 0.34 | [38, 40, 39] |
| C: disp+RGB+cues | 14 | 1.433 ± 0.052 | 8.14 ± 0.21 | 1.561 ± 0.060 | 9.07 ± 0.28 | [14, 13, 13] |
| C: disp+RGB+cues | 40 | 1.154 ± 0.012 | 6.82 ± 0.23 | 1.241 ± 0.010 | 7.75 ± 0.19 | [37, 40, 37] |

SGBM on val: EPE noc 1.687, D1 noc 9.61, EPE occ 1.830, D1 occ 10.62.

## Selection rule (fixed before the 40-epoch runs)

Use 40 epochs iff its mean val D1 noc beats the 14-epoch mean for at least 2 of the 3 variants.

**Selected: 40 epochs.** 40-epoch mean val D1 noc is lower for 3 of 3 variants (A, B, C); the rule needs >= 2, so 40 epochs is used.

## D1 (%) per region, val, 40 epochs

| region | SGBM noc / occ | A: disp noc / occ | B: disp+RGB noc / occ | C: disp+RGB+cues noc / occ |
|---|---|---|---|---|
| low_texture | 12.41 / 14.22 | 8.71 ± 0.74 / 10.53 ± 0.72 | 9.46 ± 0.48 / 11.28 ± 0.49 | 8.47 ± 0.54 / 10.15 ± 0.75 |
| boundary | 23.95 / 24.43 | 20.84 ± 0.37 / 21.43 ± 0.37 | 21.72 ± 0.38 / 22.15 ± 0.39 | 20.97 ± 0.39 / 21.51 ± 0.30 |
| left_border | 33.77 / 39.84 | 27.09 ± 1.04 / 34.11 ± 0.83 | 28.41 ± 0.53 / 34.98 ± 0.41 | 19.69 ± 0.82 / 27.78 ± 0.89 |
| occluded_only | - / 56.71 | - / 53.66 ± 0.35 | - / 53.25 ± 0.07 | - / 50.32 ± 3.67 |
| filled | 36.94 / 39.42 | 26.49 ± 1.83 / 29.89 ± 1.64 | 29.73 ± 1.26 / 32.68 ± 1.10 | 24.79 ± 0.75 / 27.99 ± 0.58 |
| everything_else | 3.92 / 3.92 | 2.66 ± 0.28 / 2.66 ± 0.28 | 3.09 ± 0.19 / 3.09 ± 0.19 | 2.94 ± 0.13 / 2.94 ± 0.13 |
| all | 9.61 / 10.62 | 6.87 ± 0.50 / 7.86 ± 0.49 | 7.72 ± 0.34 / 8.69 ± 0.34 | 6.82 ± 0.23 / 7.75 ± 0.19 |

Training curves (40 epochs): results/figures/m5b_training_curves_long40.png
