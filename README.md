# TinyGaze

**A tiny, personalized and quantized webcam gaze model**

CS4085 Deep Learning, Fall 2026, Effat University (supervisor: Dr Naila Marir).
Team: Danya Alshurafa and Sedra Masalha.

- Report: [`report/1_Report.pdf`](report/1_Report.pdf) (LaTeX source in [`report/`](report/), ACL template)
- Poster: [`poster/2_Poster.pdf`](poster/2_Poster.pdf)
- Video demo (1–2 min): https://youtu.be/VwdZS-5bbnE
- In-browser demo: https://dealshurafa2.github.io/TinyGaze/ (source in [`docs/`](docs/))

## Research question

Can a tiny gaze model, personalized to each new user from a few calibration images and stored with 8-bit weights, beat its baseline while being far cheaper than a strong reference model?

| Model | What it is |
|---|---|
| **M0** baseline | MobileNetV3-Small (ImageNet-pretrained), normalized 112×112 face → gaze (pitch, yaw), FP32, no calibration |
| **M1** strong reference | ResNet-18 (ImageNet-pretrained), same input, recipe, splits and seeds as M0 |
| **M2** ours | M0's backbone with weight-only INT8 weights (W8A32, ONNX) + a per-user FP32 head fitted in closed form from k calibration images |

**H1 (quality):** M2 with k = 9 lowers M0's error on unseen people by at least 15%.
**H2 (cost):** M2 is at least 3× smaller and 2× faster than M1 on CPU, and keeps at least 80% of the FP32 calibration gain.

## Main results

Leave-one-person-out over the 15 MPIIFaceGaze people, mean ± std over 3 seeds. Full tables: [`results/final/final_results.md`](results/final/final_results.md) and [`results/final/final_numbers.json`](results/final/final_numbers.json).

| Model | Error, no calibration (°) | Error, k = 9 (°) | Params (M) | Size (MB) | CPU latency, ms (median) |
|---|---|---|---|---|---|
| M0 MobileNetV3-Small FP32 | 6.56 ± 0.08 | 5.37 ± 0.05 | 1.52 | 6.08 | 1.08 |
| M1 ResNet-18 FP32 | 5.78 ± 0.30 | 3.94 ± 0.06 | 11.18 | 44.70 | 16.45 |
| **M2 INT8 weights + personal head** | 6.64 ± 0.15 | **5.44 ± 0.05** | 1.52 | 1.65 | 1.22 |

Latency: batch 1, 1 thread, ONNX Runtime 1.32.0 on a Colab x86-64 CPU ([`results/cost/cost_colab.json`](results/cost/cost_colab.json)). The mean predictor scores 11.31°.

- H1 supported: 6.56° → 5.44° is 17% lower.
- H2 supported: 27.1× smaller, 13.5× faster than M1, and keeps 94% of the FP32 calibration gain.
- Quantizing activations to 8 bits as well (W8A8) fails; see [`results/int8/int8_diagnosis.md`](results/int8/int8_diagnosis.md).

## Dataset

**MPIIFaceGaze**: 15 participants, 37,667 images. It is **not included** in this repository; download it from DaRUS. License: CC BY-NC-SA 4.0 (non-commercial use only).

Please cite both:

- A. Bulling. *MPIIFaceGaze*. DaRUS, V1, 2023. https://doi.org/10.18419/DARUS-3240
- X. Zhang, Y. Sugano, M. Fritz, A. Bulling. "It's Written All Over Your Face: Full-Face Appearance-Based Gaze Estimation." *CVPR Workshops (CVPRW)*, 2017.

No datasets or trained PyTorch weights are stored here. The only model file is the small INT8 demo model in `docs/models/` (1.6 MB), which the browser demo needs.

## Repository structure

```
tinygaze/
├── src/
│   ├── gaze_utils.py              # angle conversions, angular error, face normalization
│   ├── prepare_data.py            # raw MPIIFaceGaze -> normalized crops (one .npz per person)
│   ├── make_splits_and_stats.py   # leave-one-person-out splits, statistics, duplicate check
│   ├── train_m0.py                # M0 and M1 (--arch resnet18): profile, LOPO training, summary + curves
│   ├── overfit_check.py           # overfit-one-batch sanity test
│   ├── m1_m2.py                   # ONNX export + INT8, features, calibration, latency, final tables
│   ├── make_fig3_accuracy_vs_latency.py
│   └── HOW_TO_RUN_M1_M2.md        # notes written while planning the M1/M2 runs
├── notebooks/                     # Colab notebooks that ran everything (T4 GPU)
├── results/                       # data stats and splits, m0, m1, int8 diagnosis, cost, final tables and figures
├── report/                        # LaTeX source (main.tex, refs.bib, ACL style, figures/) and 1_Report.pdf
├── poster/                        # 2_Poster.pdf, the poster .pptx and build_poster.py
├── docs/                          # in-browser demo (GitHub Pages)
├── figures/                       # earlier figures (M0 stage)
└── requirements.txt
```

## How to run

**Google Colab (T4 GPU), recommended.** Put the DaRUS zip and `src/` in your Google Drive, open `notebooks/M1_M2_colab (1).ipynb`, set the paths in the first cell and run the cells in order. The commands it runs:

```bash
pip install -r requirements.txt

# 1. data: normalize faces, then statistics + leave-one-person-out splits
python src/prepare_data.py --raw <folder with p00..p14> --out data/mpiifg_128
python src/make_splits_and_stats.py --data data/mpiifg_128 --out results/data

# 2. M0 (MobileNetV3-Small) and M1 (ResNet-18): 15 folds x 3 seeds, 10 epochs, weights saved per fold
python src/train_m0.py --mode lopo --arch mnv3s    --data data/mpiifg_128 --out results/m0_final --seeds 0 1 2 --epochs 10 --size 112 --save-ckpt
python src/train_m0.py --mode lopo --arch resnet18 --data data/mpiifg_128 --out results/m1_ref   --seeds 0 1 2 --epochs 10 --size 112 --save-ckpt
python src/train_m0.py --mode summary --out results/m0_final
python src/train_m0.py --mode summary --out results/m1_ref

# 3. M2: ONNX export with weight-only INT8 (W8A32), features, per-user calibration (k = 0,1,3,5,9,16; 20 draws)
python src/m1_m2.py --mode export   --data data/mpiifg_128 --res results --models m0 m1 --seeds 0 1 2
python src/m1_m2.py --mode export   --data data/mpiifg_128 --res results --models m0 --seeds 0 1 2 --quant w8a32 --force
python src/m1_m2.py --mode features --data data/mpiifg_128 --res results --variants m0_fp32 m0_int8 m1_fp32 --seeds 0 1 2
python src/m1_m2.py --mode calib    --res results --variants m0_fp32 m0_int8 m1_fp32 --seeds 0 1 2 --draws 20

# 4. cost (params, MACs, size, CPU latency) and the final tables, hypotheses and figures
python src/m1_m2.py --mode bench   --res results --threads 1 4 --warmup 50 --runs 500 --tag colab
python src/m1_m2.py --mode summary --res results

# optional: the W8A8 diagnosis (static INT8 activations)
python src/m1_m2.py --mode qsweep --data data/mpiifg_128 --res results --models m0 --seeds 0 --folds 0
python src/m1_m2.py --mode qdiag  --data data/mpiifg_128 --res results --models m0 --seeds 0 --folds 0
```

**Evaluation protocol.** Fold *i* tests on person *i*, uses person *(i+1) mod 15* as the validation person (best epoch, calibration method and λ), and trains on the other 13. Test people are never used for any choice. Seeds 0, 1, 2.

**Hardware and time.** Training on a Colab NVIDIA T4: about 1.8 min per fold for M0 and 2.6 min for M1, 3.3 GPU hours for all 90 runs. Latency on one thread of a Colab x86-64 CPU.

## AI assistance

AI tools: Claude (code, editing and checking of the report and paper, demo, video slides), Gemini (two illustrative clips in the demo video), ChatGPT (a critical review of the AICCONF manuscript).

