# AICCONF new results (method: head, k = 9)

## Item 13: error of each unseen person (degrees, mean over seeds, same-session calibration as in the paper)

| person | M0 k=0 | M0 k=9 | M2 k=0 | M2 k=9 | M1 k=0 | M1 k=9 | M1-INT8 k=0 | M1-INT8 k=9 |
|---|---|---|---|---|---|---|---|---|
| p00 | 4.27 | 4.04 | 4.35 | 4.16 | 5.12 | 3.53 | 5.02 | 3.79 |
| p01 | 5.76 | 5.16 | 5.73 | 5.00 | 9.15 | 4.41 | 12.48 | 4.27 |
| p02 | 5.57 | 4.42 | 6.14 | 4.55 | 6.66 | 2.41 | 7.82 | 4.25 |
| p03 | 11.12 | 7.05 | 10.76 | 7.07 | 7.42 | 4.13 | 7.25 | 4.21 |
| p04 | 6.22 | 5.10 | 5.92 | 5.04 | 4.92 | 3.57 | 7.41 | 4.07 |
| p05 | 4.90 | 4.10 | 5.03 | 4.18 | 4.07 | 2.80 | 4.41 | 2.82 |
| p06 | 4.82 | 4.60 | 5.42 | 5.01 | 3.78 | 3.13 | 5.86 | 3.70 |
| p07 | 6.04 | 6.05 | 6.12 | 6.07 | 4.93 | 4.52 | 6.28 | 4.95 |
| p08 | 6.86 | 5.98 | 6.97 | 6.02 | 5.16 | 4.67 | 6.41 | 4.67 |
| p09 | 9.02 | 7.59 | 8.93 | 7.57 | 6.27 | 5.27 | 6.76 | 5.63 |
| p10 | 6.94 | 5.33 | 6.73 | 5.44 | 6.46 | 4.38 | 8.27 | 6.06 |
| p11 | 4.97 | 4.38 | 5.28 | 4.52 | 4.52 | 3.48 | 4.60 | 3.64 |
| p12 | 6.15 | 5.18 | 6.15 | 5.26 | 4.85 | 3.76 | 5.08 | 4.14 |
| p13 | 6.29 | 5.66 | 6.62 | 5.77 | 5.34 | 4.32 | 6.04 | 4.47 |
| p14 | 9.45 | 5.84 | 9.50 | 5.95 | 7.98 | 4.69 | 9.36 | 4.99 |
| **mean** | **6.56** | **5.37** | **6.64** | **5.44** | **5.78** | **3.94** | **6.87** | **4.38** |
| mean ± std over seeds | 6.56 ± 0.08 | 5.37 ± 0.05 | 6.64 ± 0.15 | 5.44 ± 0.05 | 5.78 ± 0.30 | 3.94 ± 0.06 | 6.87 ± 0.61 | 4.38 ± 0.40 |

## Items 4 and 13: paired tests over the 15 people (negative = first model better)

Two-sided Wilcoxon signed-rank test, n = 15 people (errors averaged over seeds), 95% percentile bootstrap over people (20,000 resamples, seed 0). Exploratory, not corrected.

| comparison | mean diff (°) | 95% CI | wins | p |
|---|---|---|---|---|
| M2 (k=9) vs. M0 (k=0) | -1.12 | [-1.74, -0.60] | 13/15 | <0.001 |
| M2 (k=9) vs. M2 (k=0) | -1.20 | [-1.76, -0.74] | 15/15 | <0.001 |
| M2 (k=0) vs. M0 (k=0) | +0.09 | [-0.05, 0.22] | 5/15 | 0.28 |
| M2 (k=9) vs. M1 (k=0) | -0.33 | [-1.13, 0.35] | 6/15 | 0.89 |
| M2 (k=9) vs. M0 (k=9) | +0.07 | [0.02, 0.14] | 3/15 | 0.03 |
| M2 (k=9) vs. M1 (k=9) | +1.50 | [1.22, 1.81] | 0/15 | <0.001 |
| M0 (k=9) vs. M0 (k=0) | -1.19 | [-1.81, -0.69] | 14/15 | <0.001 |
| M1 (k=9) vs. M1 (k=0) | -1.84 | [-2.56, -1.20] | 15/15 | <0.001 |
| M2 (k=9) vs. M1-INT8 (k=9) | +1.06 | [0.68, 1.44] | 1/15 | <0.001 |
| M1-INT8 (k=9) vs. M1 (k=9) | +0.44 | [0.20, 0.75] | 2/15 | <0.001 |

H1 check: relative reduction M2 (k=9) vs. M0 (k=0) = 17.0% (95% bootstrap CI 10–23%), without p03 14.6%.

## Item 7: INT8 recipe of the exported backbones (read from results/onnx/*/seed*/fold*_int8_recipe.txt)

- M0/M2 backbone: w8a32
- ResNet-18 INT8: no recipe file (exported with the default recipe 'minmax' = W8A8 static)  (minmax = per-channel INT8 weights + UINT8 activations, static post-training quantization, MinMax ranges from 512 training images; w8a32 = weights only)

## Item 12: calibration on some days, test on other days (head, k = 9; mean ± std over seeds of the 15-person mean)

Base = the same model without calibration, measured on exactly the same test images.

| model | protocol | test images / person | base (°) | calibrated (°) | gain (°) | gain (%) | people improved |
|---|---|---|---|---|---|---|---|
| M0 | random | 2502 | 6.56 ± 0.08 | 5.38 ± 0.08 | 1.18 | 18.0% | 15/15 (p <0.001) |
| M0 | cross_day | 2405 | 6.55 ± 0.09 | 5.63 ± 0.06 | 0.92 | 14.0% | 13/15 (p 0.001) |
| M0 | same_day | 105 | 6.46 ± 0.08 | 4.57 ± 0.03 | 1.89 | 29.3% | 15/15 (p <0.001) |
| M0 | chrono | 1254 | 6.59 ± 0.04 | 5.59 ± 0.07 | 1.00 | 15.2% | 13/15 (p <0.001) |
| M2 | random | 2502 | 6.64 ± 0.15 | 5.47 ± 0.10 | 1.17 | 17.7% | 15/15 (p <0.001) |
| M2 | cross_day | 2405 | 6.64 ± 0.15 | 5.72 ± 0.07 | 0.92 | 13.9% | 13/15 (p <0.001) |
| M2 | same_day | 105 | 6.56 ± 0.13 | 4.63 ± 0.05 | 1.93 | 29.4% | 15/15 (p <0.001) |
| M2 | chrono | 1254 | 6.70 ± 0.09 | 5.70 ± 0.06 | 1.00 | 15.0% | 14/15 (p <0.001) |
| M1 | random | 2502 | 5.78 ± 0.30 | 3.92 ± 0.04 | 1.86 | 32.1% | 15/15 (p <0.001) |
| M1 | cross_day | 2405 | 5.77 ± 0.30 | 4.15 ± 0.03 | 1.62 | 28.1% | 15/15 (p <0.001) |
| M1 | same_day | 105 | 5.75 ± 0.35 | 3.30 ± 0.03 | 2.45 | 42.6% | 15/15 (p <0.001) |
| M1 | chrono | 1254 | 5.85 ± 0.36 | 4.09 ± 0.11 | 1.76 | 30.0% | 15/15 (p <0.001) |
| M1-INT8 | random | 2502 | 6.87 ± 0.61 | 4.36 ± 0.40 | 2.51 | 36.6% | 15/15 (p <0.001) |
| M1-INT8 | cross_day | 2405 | 6.87 ± 0.61 | 4.57 ± 0.34 | 2.30 | 33.5% | 15/15 (p <0.001) |
| M1-INT8 | same_day | 105 | 6.82 ± 0.69 | 3.75 ± 0.42 | 3.08 | 45.1% | 15/15 (p <0.001) |
| M1-INT8 | chrono | 1254 | 6.97 ± 0.67 | 4.54 ± 0.37 | 2.43 | 34.8% | 15/15 (p <0.001) |

### Paired tests for the cross-day protocol (n = 15 people)

| comparison | mean diff (°) | 95% CI | wins | p |
|---|---|---|---|---|
| M2 k=9 [cross_day] vs. M2 k=0 [cross_day] | -0.92 | [-1.45, -0.47] | 13/15 | <0.001 |
| M2 k=9 [cross_day] vs. M0 k=0 [cross_day] | -0.84 | [-1.42, -0.32] | 11/15 | 0.005 |
| M2 k=9 [cross_day] vs. M0 k=9 [cross_day] | +0.08 | [0.02, 0.16] | 4/15 | 0.03 |
| M2 k=9 [cross_day] vs. M1 k=0 [cross_day] | -0.05 | [-0.89, 0.66] | 5/15 | 0.76 |
| M2 k=9 [cross_day] vs. M1 k=9 [cross_day] | +1.57 | [1.23, 1.94] | 0/15 | <0.001 |
| M2 k=9 [chrono] vs. M2 k=0 [chrono] | -1.00 | [-1.63, -0.50] | 14/15 | <0.001 |
| M2 k=9 [chrono] vs. M0 k=0 [chrono] | -0.90 | [-1.59, -0.33] | 12/15 | 0.005 |
| M2 k=9 [chrono] vs. M0 k=9 [chrono] | +0.11 | [0.03, 0.19] | 3/15 | 0.02 |
| M2 k=9 [chrono] vs. M1 k=0 [chrono] | -0.15 | [-1.01, 0.57] | 6/15 | 0.80 |
| M2 k=9 [chrono] vs. M1 k=9 [chrono] | +1.60 | [1.17, 2.06] | 1/15 | <0.001 |
| M2 k=9 [cross_day] vs. M2 k=9 [same_day] | +1.08 | [0.82, 1.38] | 0/15 | <0.001 |

### M2 per person, cross-day (°)

| person | base | calibrated | change |
|---|---|---|---|
| p00 | 4.35 | 4.28 | -0.08 |
| p01 | 5.73 | 5.15 | -0.57 |
| p02 | 6.13 | 4.74 | -1.38 |
| p03 | 10.76 | 7.96 | -2.80 |
| p04 | 5.92 | 5.17 | -0.75 |
| p05 | 5.02 | 4.32 | -0.70 |
| p06 | 5.43 | 5.23 | -0.20 |
| p07 | 6.12 | 6.50 | +0.38 |
| p08 | 6.97 | 6.01 | -0.96 |
| p09 | 8.93 | 7.76 | -1.17 |
| p10 | 6.73 | 5.85 | -0.89 |
| p11 | 5.29 | 4.64 | -0.65 |
| p12 | 6.06 | 5.43 | -0.64 |
| p13 | 6.65 | 6.73 | +0.08 |
| p14 | 9.47 | 5.97 | -3.50 |
