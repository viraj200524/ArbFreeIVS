**Calibration of every projection family (vol points, all calibrated days).**

| Family | NIFTY dim | NIFTY RMSE | NIFTY p50 | SPY dim | SPY RMSE | SPY p50 | Calendar-free |
|---|---:|---:|---:|---:|---:|---:|---|
| CTMC regime switching | 54 | 0.79 | 0.54 | 144 | 2.62 | 2.62 | no (normalisation) |
| Double-exponential JD (Kou) | 30 | 0.66 | 0.41 | 80 | 0.90 | 0.71 | yes |
| Gaussian-mixture JD | 42 | 0.57 | 0.32 | 112 | 0.72 | 0.54 | yes |
| CGMY / KoBoL | 30 | 0.71 | 0.43 | 80 | 1.12 | 0.97 | yes |
| MRS-J (ours) | 34 | 0.81 | 0.55 | 74 | 1.53 | 1.31 | yes |
| global eSSVI | 18 | 0.54 | 0.29 | 48 | 1.22 | 1.17 | yes |
| eSSVI×2 mixture (ours) | 37 | 0.45 | 0.18 | 97 | 0.54 | 0.50 | yes |
| eSSVI×3 mixture (ours) | 56 | 0.45 | 0.18 | 146 | 0.38 | 0.34 | yes |

**NIFTY: base paper's held-out protocol** (multivariate W1 to the test set, vol points; 1197 train / 555 test surfaces; real test valid 91.4%).

| Model | z=3 | z=5 | z=10 | z=15 | Best | SWD (best) | Valid % | Calendar % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CTMC-CVAE (VIX) | 8.38 | 8.36 | 8.29 | 8.39 | 8.00 | 0.64 | 100.0 | 100.0 |
| CTMC-VAE | 27.62 | 28.25 | 27.19 | 27.90 | 22.90 | 2.39 | 100.0 | 100.0 |
| DE-JD-VAE | 26.71 | 27.43 | 26.72 | 26.97 | 22.21 | 2.35 | 100.0 | 100.0 |
| GM-JD-VAE | 26.77 | 26.96 | 26.49 | 26.46 | 21.99 | 2.31 | 100.0 | 100.0 |
| CGMY/KoBoL-VAE | 28.17 | 27.39 | 27.19 | 27.13 | 23.27 | 2.48 | 100.0 | 100.0 |
| IV-VAE | 29.27 | 30.02 | 30.08 | 30.34 | 27.68 | 2.95 | 99.7 | 100.0 |
| PCA+KDE (CTMC) | 28.06 | 27.04 | 29.03 | 28.88 | 27.04 | 2.81 | 100.0 | 100.0 |
| Empirical (training set) | | | | | 28.34 | 2.96 | 94.7 | 96.7 |
| **MRS-J + CFM (ours)** | | | | | 30.62 | 3.26 | 100.0 | 100.0 |
| **Exact LFM eSSVIx3 (ours)** | | | | | 29.35 ± 0.46 | 3.08 | 100.0 | 100.0 |
| **Exact LFM eSSVIx2 (ours)** | | | | | 29.16 | 3.06 | 100.0 | 100.0 |
| **Exact LFM eSSVIx3 + VIX (ours)** | | | | | 7.75 ± 0.04 | 0.56 | 100.0 | 100.0 |
| **Exact LFM eSSVIx2 + VIX (ours)** | | | | | 7.84 | 0.58 | 100.0 | 100.0 |

Bootstrap 95% intervals of W1(ours) − W1(base model), best setting of each base model:

- Exact LFM eSSVIx3 vs Empirical (Empirical): +1.58 [-4.99, +8.83]
- Exact LFM eSSVIx3 vs CTMC-VAE (VAE_NJZB_b10_z3_posterior): +5.49 [-1.12, +11.82]
- Exact LFM eSSVIx3 vs CTMC-CVAE (CVAE_NJZB_b1_z10_posterior): +21.52 [+16.67, +26.18]
- Exact LFM eSSVIx3 vs DE-JD-VAE (VAE_DEJD_b10_z3_posterior): +6.25 [+0.25, +13.41]
- Exact LFM eSSVIx3 vs GM-JD-VAE (VAE_GMJD_b10_z10_posterior): +6.68 [-0.56, +13.24]
- Exact LFM eSSVIx3 vs CGMY/KoBoL-VAE (VAE_CGMY_b10_z15_posterior): +5.38 [-1.02, +11.18]
- Exact LFM eSSVIx3 vs IV-VAE (VAE_IV_b10_z3_posterior): +2.03 [-4.69, +8.05]
- Exact LFM eSSVIx3 vs PCA+KDE (PCA_NJZB_k5): +2.50 [-2.59, +9.22]
- Exact LFM eSSVIx3 + VIX vs Empirical (Empirical): -20.04 [-23.89, -15.79]
- Exact LFM eSSVIx3 + VIX vs CTMC-VAE (VAE_NJZB_b10_z3_posterior): -15.99 [-20.18, -11.77]
- Exact LFM eSSVIx3 + VIX vs CTMC-CVAE (CVAE_NJZB_b1_z10_posterior): -0.02 [-0.57, +0.55]
- Exact LFM eSSVIx3 + VIX vs DE-JD-VAE (VAE_DEJD_b10_z3_posterior): -15.15 [-19.23, -11.57]
- Exact LFM eSSVIx3 + VIX vs GM-JD-VAE (VAE_GMJD_b10_z10_posterior): -15.61 [-21.08, -10.81]
- Exact LFM eSSVIx3 + VIX vs CGMY/KoBoL-VAE (VAE_CGMY_b10_z15_posterior): -16.40 [-20.41, -12.19]
- Exact LFM eSSVIx3 + VIX vs IV-VAE (VAE_IV_b10_z3_posterior): -20.00 [-25.19, -15.43]
- Exact LFM eSSVIx3 + VIX vs PCA+KDE (PCA_NJZB_k5): -18.99 [-23.13, -14.42]

**SPY: base paper's held-out protocol** (multivariate W1 to the test set, vol points; 502 train / 506 test surfaces; real test valid 17.8%).

| Model | z=3 | z=5 | z=10 | z=15 | Best | SWD (best) | Valid % | Calendar % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CTMC-CVAE (VIX) | 68.18 | 68.06 | 67.41 | 67.61 | 65.49 | 2.15 | 98.8 | 98.8 |
| CTMC-VAE | 91.39 | 93.10 | 93.78 | 95.24 | 89.29 | 3.00 | 100.0 | 100.0 |
| DE-JD-VAE | 66.26 | 67.02 | 68.55 | 66.68 | 63.63 | 2.02 | 100.0 | 100.0 |
| GM-JD-VAE | 66.43 | 67.72 | 65.58 | 65.78 | 62.63 | 2.01 | 100.0 | 100.0 |
| CGMY/KoBoL-VAE | 67.32 | 70.70 | 70.83 | 67.90 | 63.99 | 2.09 | 100.0 | 100.0 |
| IV-VAE | 67.60 | 66.41 | 67.50 | 67.84 | 65.50 | 2.13 | 4.8 | 89.1 |
| PCA+KDE (CTMC) | 87.22 | 89.68 | 90.29 | 87.57 | 87.22 | 2.92 | 100.0 | 100.0 |
| Empirical (training set) | | | | | 64.84 | 2.07 | 15.0 | 100.0 |
| **MRS-J + CFM (ours)** | | | | | 68.06 | 2.31 | 100.0 | 100.0 |
| **Exact LFM eSSVIx3 (ours)** | | | | | 62.51 ± 3.11 | 2.00 | 100.0 | 100.0 |
| **Exact LFM eSSVIx2 (ours)** | | | | | 62.87 | 1.98 | 100.0 | 100.0 |
| **Exact LFM eSSVIx3 + VIX (ours)** | | | | | 37.67 ± 0.21 | 1.08 | 100.0 | 100.0 |
| **Exact LFM eSSVIx2 + VIX (ours)** | | | | | 39.88 | 1.14 | 100.0 | 100.0 |

Bootstrap 95% intervals of W1(ours) − W1(base model), best setting of each base model:

- Exact LFM eSSVIx3 vs Empirical (Empirical): -8.98 [-20.30, +5.49]
- Exact LFM eSSVIx3 vs CTMC-VAE (VAE_NJZB_b10_z3_posterior): -29.44 [-42.52, -16.27]
- Exact LFM eSSVIx3 vs CTMC-CVAE (CVAE_NJZB_b10_z15_posterior): -7.67 [-15.87, +3.47]
- Exact LFM eSSVIx3 vs DE-JD-VAE (VAE_DEJD_b10_z3_posterior): -3.03 [-15.04, +7.86]
- Exact LFM eSSVIx3 vs GM-JD-VAE (VAE_GMJD_b10_z15_posterior): -4.58 [-18.76, +8.08]
- Exact LFM eSSVIx3 vs CGMY/KoBoL-VAE (VAE_CGMY_b10_z15_posterior): -3.84 [-15.31, +7.94]
- Exact LFM eSSVIx3 vs IV-VAE (VAE_IV_b1_z5_posterior): -6.49 [-21.09, +7.63]
- Exact LFM eSSVIx3 vs PCA+KDE (PCA_NJZB_k3): -28.71 [-40.82, -17.92]
- Exact LFM eSSVIx3 + VIX vs Empirical (Empirical): -28.84 [-39.27, -18.73]
- Exact LFM eSSVIx3 + VIX vs CTMC-VAE (VAE_NJZB_b10_z3_posterior): -48.44 [-61.74, -38.88]
- Exact LFM eSSVIx3 + VIX vs CTMC-CVAE (CVAE_NJZB_b10_z15_posterior): -27.03 [-29.81, -22.95]
- Exact LFM eSSVIx3 + VIX vs DE-JD-VAE (VAE_DEJD_b10_z3_posterior): -22.98 [-33.10, -14.59]
- Exact LFM eSSVIx3 + VIX vs GM-JD-VAE (VAE_GMJD_b10_z15_posterior): -23.72 [-36.31, -13.71]
- Exact LFM eSSVIx3 + VIX vs CGMY/KoBoL-VAE (VAE_CGMY_b10_z15_posterior): -22.89 [-33.36, -14.78]
- Exact LFM eSSVIx3 + VIX vs IV-VAE (VAE_IV_b1_z5_posterior): -25.62 [-36.91, -14.68]
- Exact LFM eSSVIx3 + VIX vs PCA+KDE (PCA_NJZB_k3): -47.43 [-56.40, -37.47]
