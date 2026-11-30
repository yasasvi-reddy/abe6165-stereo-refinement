# Baseline tuning grid (val split, 20 scenes, pooled over pixels)

| method | params | EPE noc (px) | D1 noc (%) | density | chosen |
|---|---|---|---|---|---|
| bm | block_size=9 | 6.791 | 23.21 | 0.459 |  |
| bm | block_size=15 | 4.247 | 17.13 | 0.436 | **yes** |
| bm | block_size=21 | 4.220 | 21.36 | 0.405 |  |
| sgbm | block_size=3, uniqueness_ratio=5 | 1.945 | 10.65 | 0.787 |  |
| sgbm | block_size=3, uniqueness_ratio=10 | 1.867 | 10.55 | 0.762 |  |
| sgbm | block_size=3, uniqueness_ratio=15 | 1.765 | 10.37 | 0.733 |  |
| sgbm | block_size=5, uniqueness_ratio=5 | 1.812 | 9.96 | 0.799 |  |
| sgbm | block_size=5, uniqueness_ratio=10 | 1.740 | 9.88 | 0.779 |  |
| sgbm | block_size=5, uniqueness_ratio=15 | 1.670 | 9.74 | 0.753 |  |
| sgbm | block_size=7, uniqueness_ratio=5 | 1.782 | 9.73 | 0.805 |  |
| sgbm | block_size=7, uniqueness_ratio=10 | 1.720 | 9.64 | 0.786 |  |
| sgbm | block_size=7, uniqueness_ratio=15 | 1.687 | 9.61 | 0.763 | **yes** |
| wls | lambda=4000, sigma_color=0.8 | 2.180 | 12.33 | 0.852 | **yes** |
| wls | lambda=4000, sigma_color=1.5 | 2.204 | 13.57 | 0.879 |  |
| wls | lambda=4000, sigma_color=2.0 | 2.247 | 14.85 | 0.886 |  |
| wls | lambda=8000, sigma_color=0.8 | 2.182 | 12.52 | 0.855 |  |
| wls | lambda=8000, sigma_color=1.5 | 2.233 | 14.44 | 0.882 |  |
| wls | lambda=8000, sigma_color=2.0 | 2.301 | 16.15 | 0.888 |  |
| wls | lambda=16000, sigma_color=0.8 | 2.177 | 12.78 | 0.858 |  |
| wls | lambda=16000, sigma_color=1.5 | 2.262 | 15.42 | 0.883 |  |
| wls | lambda=16000, sigma_color=2.0 | 2.365 | 17.60 | 0.890 |  |

WLS rows use the chosen SGBM: {'block_size': 7, 'uniqueness_ratio': 15}.
