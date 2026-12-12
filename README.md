# TinyGaze

**Can a compressed webcam gaze model still personalize to new users?**

CS4085 Deep Learning, Fall 2026, Effat University (supervisor: Dr Naila Marir).
Team: Danya Alshurafa and Sedra Masalha. Track B (research paper). Course theme: *Tiny Deep Learning Models*.

TinyGaze is a tiny deep learning model that lets users control a computer hands-free, pointing by looking and clicking by blinking, using only a webcam. It adapts to each new user from a few calibration dots and is compressed to run in real time in the browser. The goal is a low-cost way for people who cannot use a mouse to point and click with their eyes.

![M0 architecture](figures/m0_architecture.png)

## 🔴 Live demo

**Website and in-browser demo: https://dealshurafa2.github.io/tinygaze/**

Open it on a laptop, press *Start camera*, calibrate with 9 dots, and compare the gaze before and after personalization.
The INT8 model (1.6 MB) runs locally with ONNX Runtime Web; no video leaves your device. Source: [`docs/`](docs/).

## Research question

> Can a tiny, compressed gaze model still personalize to a new person from a few calibration samples, and how much does personalization actually help?

| Model | What it is | Status |
|---|---|---|
| **M0** baseline | MobileNetV3-Small (ImageNet-pretrained), normalized 112×112 face → gaze (pitch, yaw), L1 loss | ✅ Done |
| **M1** personalization | M0 adapted to a new person from k = 3 / 5 / 9 calibration samples: fine-tuning, MAML, ridge calibration | Planned (Item 3) |
| **M2** compression | M1 with an INT8-quantized backbone and a small float head personalized on-device; ONNX Runtime Web | Planned (Item 3) |

**Hypotheses.** H1: with 9 samples, M1 lowers the error on unseen people by ≥15% vs M0. H2: M2 is ≥3× smaller and ≥2× faster than M1 and keeps ≥80% of M1's improvement.

## Results so far (M0)

Leave-one-person-out over the 15 MPIIFaceGaze participants, 3 seeds:

| Model | Mean angular error | Params | MACs (112×112) | Size (fp32) |
|---|---|---|---|---|
| Mean predictor (reference) | 11.31° | – | – | – |
| **M0** (MobileNetV3-Small) | **6.56 ± 0.08°** | 1.52 M | 15.9 M | 6.08 MB |

- Overfit-one-batch test passed (72.7° → 0.002° on 32 images).
- Errors differ a lot between people (about 4° to 11°), which is why we personalize in M1.
- Full per-person table: [`results/m0/m0_results.md`](results/m0/m0_results.md)

<p>
<img src="figures/m0_per_person.png" width="49%">
<img src="figures/m0_loss_curves.png" width="49%">
</p>

## Dataset

**MPIIFaceGaze**: 15 participants, 37,667 annotated laptop-webcam images. It is **not included** in this repository; download it from DaRUS.

Please cite both:

- A. Bulling. *MPIIFaceGaze*. DaRUS, V1, 2023. https://doi.org/10.18419/DARUS-3240
- X. Zhang, Y. Sugano, M. Fritz, A. Bulling. "It's Written All Over Your Face: Full-Face Appearance-Based Gaze Estimation." *CVPR Workshops (CVPRW)*, 2017.

License: **CC BY-NC-SA 4.0** (non-commercial use only).

We normalize each face to a canonical camera view (Sugano et al. 2014; Zhang et al. 2018), then crop it to 128×128:

![normalized faces](figures/normalization_examples.png)

## Repository structure

```
TinyGaze/
├── src/
│   ├── gaze_utils.py              # angle conversions, angular error, face normalization
│   ├── prepare_data.py            # raw MPIIFaceGaze -> normalized 128x128 crops (one .npz per person)
│   ├── make_splits_and_stats.py   # leave-one-person-out splits with sample IDs, statistics, duplicate check
│   ├── train_m0.py                # M0: params/MACs, LOPO training + evaluation, results table + curves
│   └── overfit_check.py           # overfit-one-batch sanity test
├── notebooks/
│   └── M0_pipeline_colab.ipynb    # runs the whole pipeline on Google Colab
├── results/
│   ├── data/                      # dataset_stats.csv, duplicates.txt (lopo_splits.json goes here too)
│   └── m0/                        # m0_results.md, overfit_test.json, m0_profile_*.json
├── figures/                       # all figures used in the report
├── report/                        # LaTeX source of the report (ACL style; figures are in ../figures)
├── requirements.txt
└── .gitignore                     # keeps the dataset, crops and weights out of git
```

## How to run

**Easiest: Google Colab (T4 GPU).** Put the DaRUS zip and the `src/` files in your Google Drive, open `notebooks/M0_pipeline_colab.ipynb`, set the paths in the first cell, and choose *Runtime → Run all*.

**From a terminal:**

```bash
pip install -r requirements.txt

# 1. normalize faces (about 20 min)
python src/prepare_data.py --raw <folder containing p00..p14> --out data/mpiifg_128

# 2. statistics + leave-one-person-out splits
python src/make_splits_and_stats.py --data data/mpiifg_128 --out results/data

# 3. M0 cost, sanity check, training (about 30 min per seed on a T4), summary
python src/train_m0.py --mode profile --size 112 --out results/m0
python src/overfit_check.py --data data/mpiifg_128 --out results/m0
python src/train_m0.py --mode lopo --data data/mpiifg_128 --out results/m0 --seeds 0 1 2
python src/train_m0.py --mode summary --out results/m0
```

**Evaluation protocol.** Fold *i* tests on person *i*, uses person *(i+1) mod 15* only to pick the best epoch, and trains on the other 13. Test people are never used for any choice. Seeds: 0, 1, 2.

## Hardware

- Training: Google Colab, NVIDIA T4 GPU (about 1.8 min per fold).
- Latency measurements (M2): 13th Gen Intel Core i7-1355U laptop CPU (10 cores, 12 threads), 16 GB RAM; results added in Item 3.

## Links

- Report: `report/` (PDF submitted on Blackboard)

## AI assistance

We used Claude (Anthropic) to help write and debug code, explain concepts, and draft text, which we then edited. All experiments were run and checked by us. See the AI Use Statement in the report.
