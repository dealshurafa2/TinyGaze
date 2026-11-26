# M0 baseline: final result (3 seeds)

**M0 mean angular error, leave-one-person-out over 15 people: 6.56 +- 0.08 deg (seeds 0, 1, 2; std over seed means)**
Mean-predictor reference (always predict the mean training gaze): 11.31 deg.
Seed means: 6.58, 6.45, 6.65 deg.

Setup: MobileNetV3-Small, ImageNet-pretrained (torchvision IMAGENET1K_V1), 112x112 normalized face crop, 2 outputs (pitch, yaw), L1 loss, AdamW lr 1e-3 one-cycle, weight decay 1e-4, batch 128, 10 epochs, light shift + brightness/contrast augmentation, epoch chosen on the validation person only. Colab T4 GPU, about 1.8 min per fold.
Cost: 1,519,906 parameters; 15.9 M MACs at 112x112; 6.08 MB in float32.
Overfit-one-batch test: PASSED (32 images, error 72.7 deg -> 0.002 deg in 500 steps).

| test person | seed 0 | seed 1 | seed 2 | mean-predictor |
|---|---|---|---|---|
| p00 | 4.11 | 4.73 | 3.97 | 11.32 |
| p01 | 5.51 | 5.37 | 6.35 | 10.72 |
| p02 | 6.12 | 6.06 | 4.52 | 10.55 |
| p03 | 10.95 | 10.89 | 11.48 | 14.80 |
| p04 | 5.77 | 5.76 | 7.10 | 12.01 |
| p05 | 5.16 | 5.34 | 4.20 | 10.97 |
| p06 | 5.02 | 4.73 | 4.71 | 11.44 |
| p07 | 6.13 | 5.96 | 6.03 | 9.96 |
| p08 | 6.60 | 7.17 | 6.82 | 11.94 |
| p09 | 9.08 | 8.61 | 9.35 | 10.44 |
| p10 | 6.69 | 6.75 | 7.39 | 10.56 |
| p11 | 4.87 | 4.53 | 5.55 | 9.86 |
| p12 | 6.36 | 5.80 | 6.30 | 10.04 |
| p13 | 6.07 | 6.19 | 6.61 | 11.44 |
| p14 | 10.21 | 8.79 | 9.29 | 13.66 |

Observations: errors are very stable across seeds; the spread is between people (about 4 to 11 deg), with p03, p14 and p09 consistently hardest. This person-to-person gap is the motivation for M1 (personalization).

Dataset: A. Bulling, MPIIFaceGaze, DaRUS, V1, 2023, doi:10.18419/DARUS-3240; X. Zhang, Y. Sugano, M. Fritz, A. Bulling, "It's Written All Over Your Face: Full-Face Appearance-Based Gaze Estimation," CVPRW 2017. License CC BY-NC-SA 4.0.
