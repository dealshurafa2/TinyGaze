# Why MinMax INT8 broke M0, and the fix (seed 0, fold 0; error without personalization)

FP32 backbone: val 5.80°, test 4.11°.

## Recipe sweep (all ops quantized unless noted)
| recipe | val | test | size MB | latency ms (Colab CPU, 1 thread) |
|---|---|---|---|---|
| minmax | 10.29 | 11.47 | 1.85 | 1.75 |
| percentile 99.999 | 11.81 | 12.18 | 1.85 | 1.75 |
| entropy | 10.29 | 11.47 | 1.85 | 1.76 |
| convonly (Add/Mul/activations FP32) | 10.05 | 11.26 | 1.83 | 3.01 |
| lastfp32 | 10.30 | 11.46 | 3.60 | 1.74 |
| dynamic (weight-only + dynamic act.) | 11.15 | 11.82 | 1.68 | 13.56 |

## Diagnosis
- A. Weight-only INT8 (simulated in PyTorch): per-channel val 5.76 / test 4.06; per-tensor 5.71 / 4.04 → weights are not the problem.
- B. Only one block quantized (val): b00 13.71, b01 12.07, b03 7.33, b07 6.65, b05 6.12, b04 6.03, b02 5.95, others 5.78–5.88 → activation quantization of the first two blocks causes almost all of the loss.
- C. Head re-fitted (ridge) on training features: FP32 6.05 / 4.38; full INT8 8.70 / 10.18 → re-fitting the head does not rescue full INT8.

## Fix
Mixed precision: b00, b01 (mix2), + b03 (mix3), + b07 (mix4) kept FP32, the rest INT8 MinMax; picked on the validation person (`--mode qsweep --recipes mix2 mix3 mix4`, then `--quant auto`).

## Mixed precision did not fix it (seed 0, fold 0)
| recipe | val | test | size MB | latency ms |
|---|---|---|---|---|
| mix2 (b00,b01 FP32) | 10.20 | 11.29 | 1.84 | 1.56 |
| mix3 (+b03) | 10.61 | 11.45 | 1.85 | 1.59 |
| mix4 (+b07) | 10.51 | 11.41 | 1.90 | 1.56 |
Full mix2 run over 45 folds: test error without personalization 9.9–15.3° (same as MinMax). Activation rounding anywhere in the network adds up; this regression task needs finer activations than 8 bits.

## Final M2 recipe: weight-only INT8 (W8A32)
Per-output-channel symmetric INT8 weights + FP32 scale (DequantizeLinear), FP32 activations. Same error as FP32 (diag A: 5.76 vs 5.80 val), model file ~1.65 MB (3.7x smaller than M0's 6.08 MB, ~27x smaller than M1). ONNX Runtime folds the weights to FP32 at load, so CPU latency equals M0 (no speed-up over M0, still ~10x faster than M1). Full W8A8 INT8 is reported as a negative result.
