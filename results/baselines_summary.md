# Classical baselines (KITTI 2015, pooled over pixels)

Params: `{'bm': {'block_size': 15}, 'sgbm': {'block_size': 7, 'uniqueness_ratio': 15}, 'wls': {'lambda': 4000, 'sigma_color': 0.8}, '_note': 'Tuned on val split (D1 noc). FROZEN: M4 caches depend on these.'}`  
Holes filled (left neighbour, then right, then scene median) before scoring. Density = fraction of pixels the matcher itself predicted. Runtime: CPU, OpenCV with 8 threads; WLS time includes its left and right SGBM passes.

## train (140 scenes)

| method | EPE noc (px) | D1 noc (%) | EPE occ (px) | D1 occ (%) | density | ms/image |
|---|---|---|---|---|---|---|
| bm | 4.187 | 15.46 | 4.266 | 16.29 | 0.437 | 9 |
| sgbm | 1.691 | 8.50 | 1.773 | 9.40 | 0.753 | 28 |
| wls | 2.135 | 11.13 | 2.203 | 12.02 | 0.842 | 59 |

## val (20 scenes)

| method | EPE noc (px) | D1 noc (%) | EPE occ (px) | D1 occ (%) | density | ms/image |
|---|---|---|---|---|---|---|
| bm | 4.247 | 17.13 | 4.378 | 18.09 | 0.436 | 9 |
| sgbm | 1.687 | 9.61 | 1.830 | 10.62 | 0.763 | 28 |
| wls | 2.180 | 12.33 | 2.319 | 13.35 | 0.852 | 60 |

## test (40 scenes)

| method | EPE noc (px) | D1 noc (%) | EPE occ (px) | D1 occ (%) | density | ms/image |
|---|---|---|---|---|---|---|
| bm | 4.347 | 16.16 | 4.407 | 16.86 | 0.436 | 9 |
| sgbm | 1.587 | 8.15 | 1.647 | 8.89 | 0.756 | 28 |
| wls | 2.124 | 10.86 | 2.179 | 11.61 | 0.842 | 59 |
