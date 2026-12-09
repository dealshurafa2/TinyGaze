# How to run M1, M2 and the ablations (Item 3 / final)

## The three models

| | What it is | Role |
|---|---|---|
| **M0 baseline** | MobileNetV3-Small, ImageNet-pretrained, 112×112, person-independent, FP32 | the tiny starting point (Item 2) |
| **M1 strong reference** | ResNet-18, ImageNet-pretrained (torchvision `IMAGENET1K_V1`), fc → 2 outputs, same input, recipe, splits and seeds as M0 | the "big, strong" model Dr Marir's template asks for |
| **M2 ours** | M0's backbone exported to ONNX and quantized to **INT8** + a small FP32 head **personalized** to each new user from k calibration images | our contribution: tiny, fast, and adapts to the user |

**H1 (quality):** M2 with k = 9 calibration images lowers M0's error on unseen people by at least 15%.
**H2 (cost):** M2 is at least 3× smaller and 2× faster than M1 on CPU, and keeps at least 80% of the FP32 personalization gain after INT8.
(The summary script prints SUPPORTED / NOT SUPPORTED for both. Negative results are fine. Report them honestly.)

## Files

| File | What it does |
|---|---|
| `train_m0.py` (updated) | Same as Item 2, plus `--arch resnet18` for M1. `--save-ckpt` keeps the weights of each fold. |
| `m1_m2.py` (new) | `export` → ONNX FP32 + INT8 backbone and FP32 head · `features` → features of the val/test person · `calib` → personalization experiments · `bench` → params, MACs, size, CPU latency · `summary` → tables, H1/H2, figures |
| `M1_M2_colab.ipynb` | Runs everything in order on Colab |

## Personalization, simply

A new user looks at k dots. For those k images we know the true gaze, so we know how wrong the model is for this person (the *residual*). Three ways to fix it, all solved in closed form (milliseconds, no training loop, works in the browser):
- **offset**: add the average error back (shrunk a bit towards 0 when k is small).
- **affine**: offset + a small 2×2 correction of the predicted angles.
- **head**: offset + a change of the last layer's weights (ridge regression on the 1024 backbone features). This is the same as fine-tuning only the last layer with a penalty that keeps it close to the original.

The strength of the shrinkage/penalty (λ) is always picked on the **validation person** of the fold, never on the test person. For each test person and each k, we draw k random images 20 times and measure the error on all of that person's *other* images. M2 uses the method with the lowest validation error at k = 9.

## Quantization, simply

The backbone is exported to ONNX and converted to 8-bit integers with ONNX Runtime **static post-training quantization**: weights INT8 per channel, activations UINT8, value ranges measured on 512 images of the **training** people of that fold. The head stays FP32 because it is the part we personalize on the device. ONNX is also what ONNX Runtime Web runs in the browser.

## Order and time (T4 GPU)

1. Upload the new `train_m0.py` and `m1_m2.py` to `MyDrive/CS4085/code/gaze/` (replace the old `train_m0.py`).
2. Open `M1_M2_colab.ipynb` and run steps 0–2.
3. **Danya:** step 3, M0 retrained with saved weights (~30 min per seed, 3 seeds).
   **Sedra:** step 4, M1 ResNet-18 (~1–1.5 h per seed, 3 seeds), in her own Colab at the same time, writing to the same shared `CS4085/results` folder.
4. Steps 5–6: export + INT8 + personalization (CPU, roughly 30–60 min total).
5. Step 7: latency, ideally on a laptop (see below).
6. Step 8: final tables and figures. Step 9: zip the small result files.

## Latency on one laptop (what the course asks for)

On Danya's or Sedra's laptop, in a terminal, inside the `code/gaze` folder:
```
pip install torch torchvision onnx onnxruntime numpy scipy matplotlib
python m1_m2.py --mode export --random-weights --models m0 m1 --seeds 0 --folds 0 --res laptop_res
python m1_m2.py --mode bench --res laptop_res --threads 1 4 --warmup 50 --runs 500 --tag laptop --note "Danya's laptop, plugged in, other apps closed"
```
Weights don't change speed, so random weights are fine for timing. Copy `laptop_res/cost/cost_laptop.json` into `CS4085/results/cost/` and re-run step 8 with `--cost-tag laptop`. Write the laptop's CPU model in the paper.

## What to send back to Claude and push to GitHub

- `item3_results.zip` from step 9 (only small files: tables, figures, JSONs; no weights or ONNX models).
- Push the code (`train_m0.py`, `m1_m2.py`, `M1_M2_colab.ipynb`) and the contents of `results/final/`, `results/cost/` to GitHub. **Danya and Sedra should each commit the part they ran** (e.g. Danya M0 + export, Sedra M1 + figures).

## Tested before sending

Everything ran end to end in the cloud on a small fake dataset (15 people × 60 random images): training both architectures with checkpoints, ONNX export (FP32 matches PyTorch to 1e-6), INT8 quantization, features, personalization, benchmark, summary tables and figures. The accuracy numbers from fake data mean nothing. The real numbers come from Colab.

Measured from the model structure (exact, data-independent):
| | Params | MACs @112 | ONNX size |
|---|---|---|---|
| M0 MobileNetV3-Small FP32 | 1.52 M | 15.9 M | 6.08 MB |
| M1 ResNet-18 FP32 | 11.18 M | 484.8 M | 44.7 MB |
| M2 MobileNetV3-Small INT8 + FP32 head | 1.52 M | 15.9 M | 1.83 MB |

Preliminary latency on the cloud container CPU (not the final device; batch 1, 1 thread, median): M0 0.97 ms, M1 7.55 ms, M2 0.92 ms. INT8 barely speeds up MobileNetV3-Small on this x86 CPU (it is already tiny and memory-bound, and hard-swish/SE layers stay partly FP32), while it shrinks the file 3.3×. That is a real finding worth discussing in the paper ("smaller is not always faster").

Dataset: A. Bulling, MPIIFaceGaze, DaRUS, V1, 2023, https://doi.org/10.18419/DARUS-3240; X. Zhang, Y. Sugano, M. Fritz, A. Bulling, "It's Written All Over Your Face: Full-Face Appearance-Based Gaze Estimation," CVPRW 2017.
