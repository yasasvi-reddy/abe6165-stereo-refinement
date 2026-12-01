# Baselines per region (val split, pooled over pixels)

Regions overlap; `everything_else` = labeled pixels in none of the others. `occluded_only` is empty for noc by definition.

| region | method | EPE noc | D1 noc | EPE occ | D1 occ |
|---|---|---|---|---|---|
| low_texture | bm | 5.600 | 24.76 | 5.848 | 26.29 |
| low_texture | sgbm | 2.076 | 12.41 | 2.383 | 14.22 |
| low_texture | wls | 2.977 | 17.40 | 3.253 | 19.18 |
| boundary | bm | 6.652 | 35.97 | 6.689 | 36.33 |
| boundary | sgbm | 3.106 | 23.95 | 3.215 | 24.43 |
| boundary | wls | 4.454 | 32.04 | 4.541 | 32.53 |
| left_border | bm | 5.268 | 36.66 | 6.633 | 43.54 |
| left_border | sgbm | 3.737 | 33.77 | 4.967 | 39.84 |
| left_border | wls | 3.931 | 37.09 | 5.193 | 43.15 |
| occluded_only | bm | - | - | 10.431 | 62.67 |
| occluded_only | sgbm | - | - | 8.390 | 56.71 |
| occluded_only | wls | - | - | 8.702 | 60.03 |
| everything_else | bm | 3.721 | 12.94 | 3.721 | 12.94 |
| everything_else | sgbm | 1.378 | 6.58 | 1.378 | 6.58 |
| everything_else | wls | 1.650 | 7.81 | 1.650 | 7.81 |
| all | bm | 4.247 | 17.13 | 4.378 | 18.09 |
| all | sgbm | 1.687 | 9.61 | 1.830 | 10.62 |
| all | wls | 2.121 | 11.94 | 2.261 | 12.96 |
