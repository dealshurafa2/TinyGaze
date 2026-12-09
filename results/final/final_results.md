# Final results: M0 / M1 / M2 (leave-one-person-out, 15 people)

Angular error in degrees, mean ± std over seeds of the 15-person mean. Personalization uses k = 9 calibration images per new person (mean of 20 random draws), evaluated on that person's other images. M2 personalization method: **head** (chosen on validation people: offset 5.41°, affine 5.35°, head 5.19°).

## Table 2: main comparison

| Model | Error, no calibration (°) | Error, k = 9 (°) | Params (M) | MACs (M) | Size (MB) | CPU latency ms, median [IQR] |
|---|---|---|---|---|---|---|
| M0 baseline: MobileNetV3-Small FP32 | 6.56 ± 0.08 | 5.37 ± 0.05 | 1.52 | 16 | 6.08 | 1.08 [1.03–1.15] |
| M1 strong reference: ResNet-18 FP32 | 5.78 ± 0.30 | 3.94 ± 0.06 | 11.18 | 485 | 44.70 | 16.45 [13.51–17.95] |
| M2 ours: MobileNetV3-Small INT8 + personalized head | 6.64 ± 0.15 | 5.44 ± 0.05 | 1.52 | 16 | 1.65 | 1.22 [1.17–1.27] |

Latency: x86_64 (Linux-6.6.159+-x86_64-with-glibc2.39), ONNX Runtime 1.32.0, batch 1, 1 thread, 50 warm-up + 500 runs, median [IQR]. Colab CPU (fallback)
Size = ONNX file of the backbone + FP32 head. MACs counted for conv and linear layers.
M2 INT8 recipe: w8a32

## Hypotheses

- H1 (quality): M2 with k = 9 lowers the error of M0 on unseen people by ≥ 15%: 6.56° → 5.44° = 17.0% lower → **SUPPORTED**.
  - M2 vs the strong reference M1 (no calibration, 5.78°): M2 is more accurate by 0.33°.
- H2 (cost): M2 is ≥ 3× smaller and ≥ 2× faster than M1 and keeps ≥ 80% of the FP32 personalization gain: 27.1× smaller, 13.5× faster, keeps 94% of the gain → **SUPPORTED**.

## Table 3: ablations (angular error °, mean ± std over seeds)

### (a) Personalization × quantization on the M0 backbone (one factor at a time)

| Exp. | Personalization | Precision | Error (°) |
|---|---|---|---|
| E1 | none | FP32 | 6.56 ± 0.08 |
| E2 | k = 9 (head) | FP32 | 5.37 ± 0.05 |
| E3 | none | INT8 | 6.64 ± 0.15 |
| E4 = M2 | k = 9 (head) | INT8 | 5.44 ± 0.05 |

### (b) Number of calibration images k (M2 backbone, INT8)

| method | k = 0 | k = 1 | k = 3 | k = 5 | k = 9 | k = 16 |
|---|---|---|---|---|---|---|
| offset | 6.64 | 6.33 | 5.96 | 5.79 | 5.56 | 5.42 |
| affine | 6.64 | 6.33 | 5.98 | 5.81 | 5.57 | 5.41 |
| head | 6.64 | 6.33 | 5.95 | 5.74 | 5.44 | 5.15 |

### (c) Does personalization also help the big reference? (ResNet-18 FP32)

| method | k = 0 | k = 1 | k = 3 | k = 5 | k = 9 | k = 16 |
|---|---|---|---|---|---|---|
| offset | 5.78 | 5.00 | 4.44 | 4.16 | 4.02 | 3.82 |
| affine | 5.78 | 5.00 | 4.44 | 4.14 | 3.98 | 3.74 |
| head | 5.78 | 5.00 | 4.41 | 4.09 | 3.94 | 3.68 |

## Per-person error (°), mean over seeds: who benefits from personalization?

| person | M0 | M1 | M2 k=0 | M2 k=9 |
|---|---|---|---|---|
| p00 | 4.27 | 5.12 | 4.35 | 4.16 |
| p01 | 5.76 | 9.15 | 5.73 | 5.00 |
| p02 | 5.57 | 6.66 | 6.14 | 4.55 |
| p03 | 11.12 | 7.42 | 10.76 | 7.07 |
| p04 | 6.22 | 4.92 | 5.92 | 5.04 |
| p05 | 4.90 | 4.07 | 5.03 | 4.18 |
| p06 | 4.82 | 3.78 | 5.42 | 5.01 |
| p07 | 6.04 | 4.93 | 6.12 | 6.07 |
| p08 | 6.86 | 5.16 | 6.97 | 6.02 |
| p09 | 9.02 | 6.27 | 8.93 | 7.57 |
| p10 | 6.94 | 6.46 | 6.73 | 5.44 |
| p11 | 4.97 | 4.52 | 5.28 | 4.52 |
| p12 | 6.15 | 4.85 | 6.15 | 5.26 |
| p13 | 6.29 | 5.34 | 6.62 | 5.77 |
| p14 | 9.45 | 7.98 | 9.50 | 5.95 |
