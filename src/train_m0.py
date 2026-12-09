"""Step 3: the M0 baseline (and, with --arch resnet18, the M1 strong reference).

M0 = MobileNetV3-Small, ImageNet-pretrained (torchvision IMAGENET1K_V1 weights),
last layer replaced by a 2-output layer (pitch, yaw). Input: normalized face crop,
112x112 by default. Loss: L1 on (pitch, yaw) in radians. Metric: mean angular error (deg).
Evaluation: leave-one-person-out (15 folds), validation person used to pick the epoch.

Modes
  profile : parameters and MACs for the whole model and each block
  overfit : overfit-one-batch test (should reach ~0 loss on 32 fixed samples)
  lopo    : train/evaluate folds; one JSON per (seed, fold) -> resumable on Colab
  summary : combine all JSONs into the results table + loss-curve figure

Examples
  python train_m0.py --mode profile
  python train_m0.py --mode overfit --data DATA
  python train_m0.py --mode lopo --data DATA --out results/m0 --seeds 0 1 2 --folds 0 1 2 3 4
  python train_m0.py --mode summary --out results/m0

M1 (strong reference) = ResNet-18, ImageNet-pretrained (torchvision IMAGENET1K_V1), fc -> 2 outputs,
trained with exactly the same recipe, data, splits, input size and seeds as M0:
  python train_m0.py --mode lopo --arch resnet18 --data DATA --out results/m1_ref --seeds 0 1 2 --save-ckpt
"""
import argparse, glob, json, os, sys, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gaze_utils import PERSONS, angular_error_deg, set_seed
from make_splits_and_stats import lopo_folds

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # ImageNet statistics,
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)   # because the backbone was trained on ImageNet


# ------------------------------------------------------------------ model
def build_model(arch="mnv3s", pretrained=True):
    """mnv3s = M0 (MobileNetV3-Small); resnet18 = M1 strong reference (ResNet-18)."""
    if arch == "mnv3s":
        return build_m0(pretrained)
    if arch == "resnet18":
        from torchvision.models import resnet18, ResNet18_Weights
        m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 2)  # 512 -> (pitch, yaw)
        return m
    raise ValueError(arch)


def build_m0(pretrained=True):
    from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
    m = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
    # classifier = Linear(576,1024) -> Hardswish -> Dropout(0.2) -> Linear(1024,1000)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, 2)  # 1000 classes -> (pitch, yaw)
    return m


def profile(input_size=112, arch="mnv3s"):
    """Count parameters and multiply-accumulates (MACs) with forward hooks.
    MACs of a conv = output pixels x out_channels x (in_channels/groups) x k x k."""
    m = build_model(arch, pretrained=False).eval()
    macs = {}

    def hook(mod, inp, out):
        if isinstance(mod, nn.Conv2d):
            k = mod.kernel_size[0] * mod.kernel_size[1]
            macs[mod] = out.numel() * (mod.in_channels // mod.groups) * k
        elif isinstance(mod, nn.Linear):
            macs[mod] = out.numel() * mod.in_features
    hs = [mod.register_forward_hook(hook) for mod in m.modules() if isinstance(mod, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        m(torch.zeros(1, 3, input_size, input_size))
    for h in hs: h.remove()

    if arch == "mnv3s":
        blocks = [(f"features[{i}]", b) for i, b in enumerate(m.features)] + [("classifier", m.classifier)]
    else:
        blocks = [(n, b) for n, b in m.named_children() if sum(x.numel() for x in b.parameters()) or n == "avgpool"]
    rows, tot_p, tot_m = [], 0, 0
    for name, b in blocks:
        p = sum(x.numel() for x in b.parameters())
        mc = sum(macs.get(x, 0) for x in b.modules())
        rows.append((name, type(b).__name__, p, mc)); tot_p += p; tot_m += mc
    print(f"{arch}, input {input_size}x{input_size}")
    print(f"{'block':<14}{'type':<22}{'params':>12}{'MACs':>14}")
    for r in rows: print(f"{r[0]:<14}{r[1]:<22}{r[2]:>12,}{r[3]:>14,}")
    print(f"{'TOTAL':<36}{tot_p:>12,}{tot_m:>14,}")
    print(f"size (float32): {tot_p * 4 / 1e6:.2f} MB   MACs: {tot_m / 1e6:.1f} M")
    return dict(arch=arch, input_size=input_size, params=tot_p, macs=tot_m,
                blocks=[dict(block=r[0], type=r[1], params=r[2], macs=r[3]) for r in rows])


# ------------------------------------------------------------------ data
class GazeData:
    """All ~37.7k crops kept in RAM as uint8 (~1.9 GB at 128 px); batches are
    moved to the GPU and resized/normalized there, which is much faster on Colab
    than a per-image PyTorch DataLoader."""

    def __init__(self, data_dir, persons=PERSONS):
        self.img, self.gaze, self.pid = {}, {}, {}
        for p in persons:
            d = np.load(os.path.join(data_dir, f"{p}.npz"))
            self.img[p], self.gaze[p] = d["images"], d["gaze"].astype(np.float32)

    def arrays(self, persons):
        return (np.concatenate([self.img[p] for p in persons]),
                np.concatenate([self.gaze[p] for p in persons]))


def to_input(x_uint8, size, device, train):
    """uint8 NHWC (128 px) -> normalized float NCHW at `size` px.
    Train: random shift (crop 120 px at a random offset) + brightness/contrast jitter.
    Eval: centre crop 120 px. No horizontal flip (it would need the yaw sign flipped)."""
    x = torch.from_numpy(x_uint8).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
    n, _, H, _ = x.shape; c = H - 8
    if train:
        ox, oy = np.random.randint(0, 9, n), np.random.randint(0, 9, n)
        x = torch.stack([x[i, :, oy[i]:oy[i] + c, ox[i]:ox[i] + c] for i in range(n)])
        b = (torch.rand(n, 1, 1, 1, device=device) - 0.5) * 0.4         # brightness +-0.2
        k = 1 + (torch.rand(n, 1, 1, 1, device=device) - 0.5) * 0.4     # contrast  x0.8..1.2
        mu = x.mean((1, 2, 3), keepdim=True)
        x = ((x - mu) * k + mu + b).clamp(0, 1)
    else:
        x = x[:, :, 4:4 + c, 4:4 + c]
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
    return (x - MEAN.to(device)) / STD.to(device)


@torch.no_grad()
def evaluate(model, X, Y, size, device, bs=512):
    model.eval(); preds = []
    for i in range(0, len(X), bs):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            preds.append(model(to_input(X[i:i + bs], size, device, False)).float().cpu())
    P = torch.cat(preds); T = torch.from_numpy(Y)
    return dict(l1=F.l1_loss(P, T).item(), err=angular_error_deg(P, T).mean().item()), P.numpy()


# ------------------------------------------------------------------ training
def train_fold(data, fold, seed, a, device):
    set_seed(seed)
    Xtr, Ytr = data.arrays(fold["train"]); Xva, Yva = data.arrays(fold["val"])
    Xte, Yte = data.arrays(fold["test"])
    model = build_model(a.arch, pretrained=not a.scratch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * (len(Xtr) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    hist, best, best_state = [], 1e9, None
    t0 = time.time()
    for ep in range(a.epochs):
        model.train(); perm = np.random.permutation(len(Xtr)); run = []
        for i in range(0, len(perm) - a.bs + 1, a.bs):
            idx = np.sort(perm[i:i + a.bs])  # sorted indices = faster numpy gather
            x = to_input(Xtr[idx], a.size, device, True)
            y = torch.from_numpy(Ytr[idx]).to(device)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = F.l1_loss(model(x).float(), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step(); run.append(loss.item())
        va, _ = evaluate(model, Xva, Yva, a.size, device)
        hist.append(dict(epoch=ep + 1, train_l1=float(np.mean(run)), val_l1=va["l1"], val_err=va["err"]))
        print(f"  fold {fold['fold']} seed {seed} ep {ep + 1}: train L1 {hist[-1]['train_l1']:.4f} "
              f"val L1 {va['l1']:.4f} val err {va['err']:.2f} deg", flush=True)
        if va["err"] < best:  # model selection uses the VALIDATION person only
            best, best_ep = va["err"], ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    te, P = evaluate(model, Xte, Yte, a.size, device)
    # simple reference: always predict the mean training gaze
    mean_pred = np.repeat(Ytr.mean(0, keepdims=True), len(Yte), 0)
    ref = angular_error_deg(torch.from_numpy(mean_pred), torch.from_numpy(Yte)).mean().item()
    return dict(fold=fold["fold"], seed=seed, test_person=fold["test"][0], val_person=fold["val"][0],
                best_epoch=best_ep, val_err=best, test_err=te["err"], test_l1=te["l1"],
                mean_predictor_err=ref, train_minutes=(time.time() - t0) / 60, history=hist,
                config=vars(a)), best_state, P


def overfit_one_batch(data_dir, a, device):
    """Sanity check from the course: a correct model+loss can memorise 32 samples."""
    set_seed(0)
    d = np.load(os.path.join(data_dir, "p00.npz"))
    X, Y = d["images"][:32], d["gaze"][:32].astype(np.float32)
    model = build_model(a.arch, pretrained=not a.scratch).to(device); opt = torch.optim.Adam(model.parameters(), a.overfit_lr)
    x = to_input(X, a.size, device, False); y = torch.from_numpy(Y).to(device)
    # dropout off so the fit is deterministic; BatchNorm stays in training mode and we
    # measure the error in that same mode, so we judge exactly the function being fitted
    for mod in model.modules():
        if isinstance(mod, nn.Dropout): mod.p = 0.0
    model.train(); log = []
    # L1 has a constant-size gradient, so with a fixed lr Adam keeps bouncing around the
    # minimum; --overfit-cosine lets the lr decay to 0 so the fit can settle (needed for ResNet-18)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.overfit_steps) if a.overfit_cosine else None
    for step in range(1, a.overfit_steps + 1):
        loss = F.l1_loss(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        if sched: sched.step()
        if step % 25 == 0 or step == 1:
            with torch.no_grad(): err = angular_error_deg(model(x).cpu(), torch.from_numpy(Y)).mean().item()
            log.append((step, loss.item(), err))
            print(f"step {step:3d}  L1 {loss.item():.4f}  angular error {err:.2f} deg")
    passed = log[-1][2] < 1.0
    print("OVERFIT TEST", "PASSED" if passed else "FAILED", f"(final error {log[-1][2]:.2f} deg, target < 1 deg)")
    return dict(passed=passed, log=log)


def summary(out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(out, "seed*", "fold*.json")))]
    if not R: print("no results yet"); return
    seeds = sorted({r["seed"] for r in R})
    name = os.path.basename(os.path.normpath(out))
    lines = [f"# {name} leave-one-person-out results", "",
             "| test person | " + " | ".join(f"seed {s}" for s in seeds) + " | mean-predictor |",
             "|---|" + "---|" * (len(seeds) + 1)]
    by = {(r["seed"], r["test_person"]): r for r in R}
    for p in PERSONS:
        if not any((s, p) in by for s in seeds): continue
        cells = [f"{by[(s, p)]['test_err']:.2f}" if (s, p) in by else "-" for s in seeds]
        ref = next(by[(s, p)]["mean_predictor_err"] for s in seeds if (s, p) in by)
        lines.append(f"| {p} | " + " | ".join(cells) + f" | {ref:.2f} |")
    per_seed = []
    for s in seeds:
        e = [r["test_err"] for r in R if r["seed"] == s]
        per_seed.append(np.mean(e)); lines.append(f"\nseed {s}: {len(e)}/15 folds, mean error {np.mean(e):.2f} deg")
    ref_all = np.mean([r["mean_predictor_err"] for r in R if r["seed"] == seeds[0]])
    complete = [s for s in seeds if sum(r["seed"] == s for r in R) == 15]
    full = [np.mean([r["test_err"] for r in R if r["seed"] == s]) for s in complete]
    lines.append(f"\n**{name} mean angular error over 15 people: "
                 + (f"{np.mean(full):.2f} +- {np.std(full):.2f} deg ({len(full)} seeds)**" if full
                    else "incomplete (not all 15 folds done) - preliminary**"))
    lines.append(f"Mean-predictor reference: {ref_all:.2f} deg")
    open(os.path.join(out, f"{name}_results.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # loss curves averaged over folds, one line per seed
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for s in seeds:
        H = [r["history"] for r in R if r["seed"] == s]; n = min(len(h) for h in H)
        ep = np.arange(1, n + 1)
        for key, a_, ls in (("train_l1", ax[0], "-"), ("val_l1", ax[0], "--")):
            a_.plot(ep, np.mean([[h[i][key] for i in range(n)] for h in H], 0), ls,
                    label=f"{key.split('_')[0]} seed {s}")
        ax[1].plot(ep, np.mean([[h[i]["val_err"] for i in range(n)] for h in H], 0), label=f"seed {s}")
    ax[0].set(xlabel="epoch", ylabel="L1 loss (rad)", title="Train vs validation loss"); ax[0].legend(fontsize=7)
    ax[1].set(xlabel="epoch", ylabel="angular error (deg)", title="Validation error"); ax[1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(out, f"{name}_loss_curves.png"), dpi=150)
    print(f"wrote {name}_results.md and {name}_loss_curves.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["profile", "overfit", "lopo", "summary"], required=True)
    ap.add_argument("--data"); ap.add_argument("--out", default="results/m0")
    ap.add_argument("--arch", choices=["mnv3s", "resnet18"], default="mnv3s",
                    help="mnv3s = M0 baseline, resnet18 = M1 strong reference")
    ap.add_argument("--size", type=int, default=112, help="input size (112 or 96)")
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0])
    ap.add_argument("--folds", type=int, nargs="*", default=list(range(15)))
    ap.add_argument("--scratch", action="store_true", help="no ImageNet weights (ablation)")
    ap.add_argument("--overfit-lr", type=float, default=1e-3, help="overfit test lr (use 1e-4 for resnet18)")
    ap.add_argument("--overfit-steps", type=int, default=300)
    ap.add_argument("--overfit-cosine", action="store_true", help="decay the overfit-test lr to 0 (cosine)")
    ap.add_argument("--save-ckpt", action="store_true", help="save best weights per fold (~6 MB each)")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)
    if a.mode == "profile":
        os.makedirs(a.out, exist_ok=True)
        json.dump(profile(a.size, a.arch), open(os.path.join(a.out, f"{a.arch}_profile_{a.size}.json"), "w"), indent=1)
    elif a.mode == "overfit":
        os.makedirs(a.out, exist_ok=True)
        json.dump(overfit_one_batch(a.data, a, dev), open(os.path.join(a.out, "overfit_test.json"), "w"))
    elif a.mode == "summary":
        summary(a.out)
    else:
        data = GazeData(a.data); folds = lopo_folds()
        for seed in a.seeds:
            os.makedirs(os.path.join(a.out, f"seed{seed}"), exist_ok=True)
            for k in a.folds:
                path = os.path.join(a.out, f"seed{seed}", f"fold{k:02d}.json")
                if os.path.exists(path): print("skip (done):", path); continue
                res, state, P = train_fold(data, folds[k], seed, a, dev)
                json.dump(res, open(path, "w"), indent=1)
                np.save(path.replace(".json", "_pred.npy"), P)  # test predictions, for error analysis later
                if a.save_ckpt: torch.save(state, path.replace(".json", ".pt"))
                print(f"fold {k} ({res['test_person']}) seed {seed}: TEST {res['test_err']:.2f} deg "
                      f"(mean-predictor {res['mean_predictor_err']:.2f}), best epoch {res['best_epoch']}")
