# Classical baselines (KITTI 2015, pooled over pixels)

Params: `{'bm': {'block_size': 15}, 'sgbm': {'block_size': 7, 'uniqueness_ratio': 15}, 'wls': {'lambda': 500, 'sigma_color': 0.4}, '_note': 'Tuned on val split (D1 noc), round 2 grid. FROZEN: M4 caches depend on these.'}`  
Holes filled (left neighbour, then right, then scene median) before scoring. Density = fraction of pixels the matcher itself predicted. Runtime: CPU, OpenCV with 8 threads; WLS time includes its left and right SGBM passes.

## train (140 scenes)

| method | EPE noc (px) | D1 noc (%) | EPE occ (px) | D1 occ (%) | density | ms/image |
|---|---|---|---|---|---|---|
| bm | 4.187 | 15.46 | 4.266 | 16.29 | 0.437 | 9 |
| sgbm | 1.691 | 8.50 | 1.773 | 9.40 | 0.753 | 28 |
| wls | 2.019 | 10.47 | 2.090 | 11.37 | 0.783 | 59 |

## val (20 scenes)

| method | EPE noc (px) | D1 noc (%) | EPE occ (px) | D1 occ (%) | density | ms/image |
|---|---|---|---|---|---|---|
| bm | 4.247 | 17.13 | 4.378 | 18.09 | 0.436 | 9 |
| sgbm | 1.687 | 9.61 | 1.830 | 10.62 | 0.763 | 28 |
| wls | 2.121 | 11.94 | 2.261 | 12.96 | 0.793 | 58 |

## test (40 scenes)

| method | EPE noc (px) | D1 noc (%) | EPE occ (px) | D1 occ (%) | density | ms/image |
|---|---|---|---|---|---|---|
| bm | 4.347 | 16.16 | 4.407 | 16.86 | 0.436 | 9 |
| sgbm | 1.587 | 8.15 | 1.647 | 8.89 | 0.756 | 28 |
| wls | 1.991 | 10.03 | 2.045 | 10.80 | 0.778 | 58 |
