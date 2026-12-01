# Cue analysis (val split, SGBM prediction, noc labeled pixels)

Labeled noc pixels: 1761775. Cues: e_LR cap 10.0, gradient window 7, tau 9.6495.

### SGBM error by e_LR bin

| bin | % of labeled px | EPE (px) | D1 (%) |
|---|---|---|---|
| [0, 0.5) | 78.78 | 0.967 | 3.85 |
| [0.5, 1) | 4.68 | 1.957 | 12.01 |
| [1, 2) | 2.72 | 2.461 | 17.26 |
| [2, 5) | 2.85 | 3.737 | 51.21 |
| [5, 10.0) | 2.01 | 5.300 | 57.87 |
| cap (= 10): measured >= 10 or impossible match | 4.36 | 9.480 | 48.42 |
| lr_unknown (d_R invalid) | 4.60 | 3.054 | 17.75 |

### SGBM error by gradient decile (D1 = lowest texture)

| bin | % of labeled px | EPE (px) | D1 (%) |
|---|---|---|---|
| D1: [0.0, 5.9) | 10.00 | 2.361 | 15.19 |
| D2: [5.9, 9.6) | 10.00 | 1.791 | 9.63 |
| D3: [9.6, 14.5) | 10.00 | 1.562 | 8.51 |
| D4: [14.5, 20.7) | 10.00 | 1.462 | 8.62 |
| D5: [20.7, 28.6) | 10.00 | 1.410 | 7.52 |
| D6: [28.6, 39.3) | 10.00 | 1.361 | 6.96 |
| D7: [39.3, 55.6) | 10.00 | 1.519 | 8.14 |
| D8: [55.6, 82.2) | 10.00 | 1.667 | 8.89 |
| D9: [82.2, 131.7) | 10.00 | 1.721 | 10.00 |
| D10: [131.7, 401.0] | 10.00 | 2.018 | 12.67 |

### Spearman rank correlation with |SGBM error|

- e_LR vs |error|, all labeled px (lr_unknown counted as e_LR = 0): +0.216
- e_LR vs |error|, excluding lr_unknown px: +0.290
- window gradient vs |error|: -0.039

### Region pixel counts (val; regions overlap, so rows need not sum to the total)

| region | noc px | % of noc | occ px | % of occ |
|---|---|---|---|---|
| low_texture | 352359 | 20.00 | 363148 | 20.17 |
| boundary | 81426 | 4.62 | 83161 | 4.62 |
| left_border | 106601 | 6.05 | 144913 | 8.05 |
| occluded_only | 0 | 0.00 | 38312 | 2.13 |
| everything_else | 1257024 | 71.35 | 1257024 | 69.83 |
| all | 1761775 | 100.00 | 1800087 | 100.00 |
