"""Overfit-one-batch test, version 2 (replaces `train_m0.py --mode overfit`).

Why a v2: in the first run the model clearly memorised the 32 images (error fell
from 72.7 deg to 0.9 deg at step 275), but with a constant learning rate the error
kept bouncing (2.0 deg at the last step), so the strict "< 1 deg at the end" check
said FAILED. Here the learning rate decays to zero (cosine), so the fit settles,
and we run 500 steps. The model, data and loss are exactly the same as M0.

Usage (Colab):  !python "$CODE/overfit_check.py" --data "$DATA" --out "$RES/m0"
Writes RES/m0/overfit_test.json and overfit_test.png.
"""
import argparse, json, os, sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gaze_utils import angular_error_deg, set_seed
from train_m0 import build_m0, to_input

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--out", default="results/m0")
ap.add_argument("--size", type=int, default=112); ap.add_argument("--steps", type=int, default=500)
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
set_seed(0); os.makedirs(a.out, exist_ok=True)

d = np.load(os.path.join(a.data, "p00.npz"))
X, Y = d["images"][:32], d["gaze"][:32].astype(np.float32)
model = build_m0().to(dev)
model.classifier[2].p = 0.0                     # dropout off: deterministic fit
opt = torch.optim.Adam(model.parameters(), 1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)   # lr 1e-3 -> 0
x = to_input(X, a.size, dev, False); y = torch.from_numpy(Y).to(dev)
model.train(); log = []
for step in range(1, a.steps + 1):
    loss = F.l1_loss(model(x), y)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if step == 1 or step % 25 == 0:
        with torch.no_grad():
            err = angular_error_deg(model(x).cpu(), torch.from_numpy(Y)).mean().item()
        log.append((step, loss.item(), err))
        print(f"step {step:3d}  L1 {loss.item():.4f}  angular error {err:.2f} deg")
passed = log[-1][2] < 1.0
print("OVERFIT TEST", "PASSED" if passed else "FAILED", f"(final error {log[-1][2]:.2f} deg, target < 1 deg)")
json.dump(dict(passed=passed, steps=a.steps, lr="1e-3 cosine to 0", log=log),
          open(os.path.join(a.out, "overfit_test.json"), "w"))

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
s, l, e = zip(*log)
plt.figure(figsize=(4.5, 3)); plt.plot(s, e, marker="o", ms=3)
plt.axhline(1.0, ls="--", c="grey"); plt.yscale("log")
plt.xlabel("step"); plt.ylabel("angular error on the 32 images (deg)")
plt.title("Overfit-one-batch test (M0)"); plt.tight_layout()
plt.savefig(os.path.join(a.out, "overfit_test.png"), dpi=150)
