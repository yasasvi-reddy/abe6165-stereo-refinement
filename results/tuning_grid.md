# Baseline tuning grid (val split, 20 scenes, pooled over pixels)

| method | params | EPE noc (px) | D1 noc (%) | density | chosen |
|---|---|---|---|---|---|
| bm | block_size=9 | 6.791 | 23.21 | 0.459 |  |
| bm | block_size=15 | 4.247 | 17.13 | 0.436 | **yes** |
| bm | block_size=21 | 4.220 | 21.36 | 0.405 |  |
| sgbm | block_size=7, uniqueness_ratio=10 | 1.720 | 9.64 | 0.786 |  |
| sgbm | block_size=7, uniqueness_ratio=15 | 1.687 | 9.61 | 0.763 | **yes** |
| sgbm | block_size=7, uniqueness_ratio=20 | 1.654 | 9.64 | 0.735 |  |
| sgbm | block_size=7, uniqueness_ratio=25 | 1.632 | 9.71 | 0.702 |  |
| sgbm | block_size=9, uniqueness_ratio=10 | 1.786 | 9.79 | 0.789 |  |
| sgbm | block_size=9, uniqueness_ratio=15 | 1.736 | 9.72 | 0.766 |  |
| sgbm | block_size=9, uniqueness_ratio=20 | 1.704 | 9.75 | 0.738 |  |
| sgbm | block_size=9, uniqueness_ratio=25 | 1.690 | 9.95 | 0.704 |  |
| sgbm | block_size=11, uniqueness_ratio=10 | 2.810 | 11.62 | 0.774 |  |
| sgbm | block_size=11, uniqueness_ratio=15 | 2.796 | 11.60 | 0.750 |  |
| sgbm | block_size=11, uniqueness_ratio=20 | 2.740 | 11.71 | 0.723 |  |
| sgbm | block_size=11, uniqueness_ratio=25 | 2.600 | 11.74 | 0.690 |  |
| wls | lambda=500, sigma_color=0.4 | 2.121 | 11.94 | 0.793 | **yes** |
| wls | lambda=500, sigma_color=0.6 | 2.168 | 12.00 | 0.822 |  |
| wls | lambda=500, sigma_color=0.8 | 2.181 | 11.98 | 0.840 |  |
| wls | lambda=1000, sigma_color=0.4 | 2.149 | 12.05 | 0.797 |  |
| wls | lambda=1000, sigma_color=0.6 | 2.178 | 12.10 | 0.826 |  |
| wls | lambda=1000, sigma_color=0.8 | 2.179 | 12.06 | 0.845 |  |
| wls | lambda=2000, sigma_color=0.4 | 2.147 | 12.12 | 0.801 |  |
| wls | lambda=2000, sigma_color=0.6 | 2.186 | 12.19 | 0.830 |  |
| wls | lambda=2000, sigma_color=0.8 | 2.187 | 12.19 | 0.849 |  |
| wls | lambda=4000, sigma_color=0.4 | 2.151 | 12.18 | 0.805 |  |
| wls | lambda=4000, sigma_color=0.6 | 2.190 | 12.26 | 0.834 |  |
| wls | lambda=4000, sigma_color=0.8 | 2.180 | 12.33 | 0.852 |  |

WLS rows use the chosen SGBM: {'block_size': 7, 'uniqueness_ratio': 15}.
