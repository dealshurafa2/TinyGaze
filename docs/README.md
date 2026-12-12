# TinyGaze website and live demo

This folder is the project website, served with GitHub Pages. It is plain HTML/CSS/JS with no build step.

- `index.html`, `style.css`: landing page (summary, architecture, results, video, team, citations).
- `js/demo.js`: live webcam demo (camera, MediaPipe Face Landmarker, ONNX Runtime Web, calibration, accuracy test, blink-to-click).
- `js/boards.js`: the gaze apps on the 3x3 grid: talk board (18 everyday phrases in English and Arabic, spoken with the
  browser's text-to-speech) and a two-step keyboard (letter group, then letter). Select by long blink or 1.5 s dwell.
- `js/gaze.js`: the maths: face normalization (browser version of `src/gaze_utils.normalize_face`), model input
  (same as `train_m0.to_input` eval: 128 px crop, centre 120 px, 112 px, ImageNet normalization),
  screen geometry, and the M2 "head" personalization (same as `m1_m2.fit_predict`, method `head`).
- `models/m2_backbone_int8.onnx`: M2 backbone, MobileNetV3-Small INT8 (W8A32), exported by `src/m1_m2.py --mode export`
  (seed 0, LOPO fold 00, so it was trained without participant p00).
- `models/m2_head.json`: the trained Linear(1024 -> 2) head of the same checkpoint (`fold00_head.npz`).

Everything runs in the visitor's browser. No image or video leaves the device.

## Differences from the paper setting

The paper normalizes faces using the calibrated camera and 3D head pose that MPIIFaceGaze provides. The browser does not have
those, so `gaze.js` estimates them: focal length = 0.85 x image width, face depth from the outer-eye-corner distance
(90 mm average), head roll from the eye line, and the screen size from the drop-down. The live error is therefore larger
than the 5.44 degrees reported on MPIIFaceGaze. Calibration absorbs part of this setup error. The lambda of the personal
head is chosen by leave-one-dot-out on the 9 calibration dots (the paper chose it on a validation person).

## Run locally

```
cd docs
python -m http.server 8000
```
Then open http://localhost:8000 (the camera only works on `localhost` or `https`).

## Add the demo video

In `index.html`, find `id="video-slot"` and replace the placeholder `<span>` with the YouTube embed shown in the comment there.

## Dataset

MPIIFaceGaze: A. Bulling. *MPIIFaceGaze*. DaRUS, V1, 2023. https://doi.org/10.18419/DARUS-3240 ;
X. Zhang, Y. Sugano, M. Fritz, A. Bulling. "It's Written All Over Your Face: Full-Face Appearance-Based Gaze Estimation." CVPRW 2017.
