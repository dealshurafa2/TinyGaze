"""AICCONF revision, item 14: inference speed on a real laptop and the time of the calibration step.

Run on ONE laptop, plugged in, other apps closed, from the repository folder:
    pip install torch torchvision onnx onnxruntime numpy
    python src/laptop_timing.py --note "Danya's laptop, plugged in, other apps closed"
It writes results/cost/cost_laptop.json and results/cost/calib_time_laptop.json and prints a summary.
Takes about 3-5 minutes. Send both JSON files back (and push them to GitHub).

What is measured
  1) Latency of the network for one image (batch 1), ONNX Runtime, 1 and 4 threads, 50 warm-up
     + 500 timed runs, median and IQR: M0 (FP32), M1 ResNet-18 (FP32), M2 (INT8 weights, W8A32) and
     ResNet-18 INT8 (W8A8 static, as in the paper). Same settings as the paper's Table II.
     Weights do not change the speed, so M0/M1 are exported with random weights (as in m1_m2.py
     --random-weights). The trained M2 backbone that ships with the browser demo
     (docs/models/m2_backbone_int8.onnx) is timed as well, as a check.
  2) Calibration step of M2 for k = 9 (and k = 16):
       a. features: the backbone runs once per calibration frame (k single-image calls),
       b. fit: the closed-form head update (shrunk mean offset + kernel ridge on the 1024-d features)
          with a fixed lambda, as in the paper,
       c. fit with lambda search: leave-one-out over the k samples for 6 lambdas, as the browser demo does,
     each repeated many times, median reported. This is compute time only. In the browser prototype
     each of the 9 dots is shown for 1.7 s (docs/js/demo.js, calibMs), so a user spends about 15 s
     looking at dots; that is a design value of the prototype, not a measurement.
Face detection and normalization are NOT included (same as the paper).
"""
import argparse, json, os, platform, subprocess, sys, time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)


def cpu_name():
    try:
        if platform.system() == "Windows":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True, timeout=20)
            if out.stdout.strip(): return out.stdout.strip()
        elif platform.system() == "Darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
            if out.stdout.strip(): return out.stdout.strip()
        else:
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"): return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def ram_gb():
    try:
        if platform.system() == "Windows":
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"],
                                 capture_output=True, text=True, timeout=20)
            return round(int(out.stdout.strip()) / 2**30, 1)
        if platform.system() == "Darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True)
            return round(int(out.stdout.strip()) / 2**30, 1)
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except Exception:
        return None


def session(path, threads):
    import onnxruntime as ort, onnx
    # same session options as m1_m2.session_options (the paper's benchmark): for weight-only INT8
    # models QDQ handling is switched off so the INT8 weights are expanded to FP32 once at load time
    so = ort.SessionOptions()
    if threads: so.intra_op_num_threads = threads
    ops = {n.op_type for n in onnx.load(path, load_external_data=False).graph.node}
    if "DequantizeLinear" in ops and "QuantizeLinear" not in ops:
        so.add_session_config_entry("session.disable_quant_qdq", "1")
    so.inter_op_num_threads = 1
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def latency(path, W, b, size, threads, warmup, runs):
    s = session(path, threads)
    x = np.random.default_rng(0).standard_normal((1, 3, size, size)).astype(np.float32)
    for _ in range(warmup):
        s.run(None, {"image": x})[0] @ W.T + b
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        s.run(None, {"image": x})[0] @ W.T + b
        t.append((time.perf_counter() - t0) * 1000)
    q1, med, q3 = np.percentile(t, [25, 50, 75])
    return dict(median=round(float(med), 3), q1=round(float(q1), 3), q3=round(float(q3), 3),
                iqr=round(float(q3 - q1), 3))


def fit_head(F, B, Y, lam, lam_b=0.0):
    """M2 head update (same estimator as m1_m2.fit_predict, 'head'): returns dW (dim, 2), mu_f, offset."""
    k = len(Y)
    R = Y - B
    off = R.sum(0) / (k + lam_b)
    Rc = R - R.mean(0)
    mu = F.mean(0); Fc = F - mu
    alpha = np.linalg.solve(Fc @ Fc.T + lam * np.eye(k), Rc)
    return Fc.T @ alpha, mu, off


def fit_with_lambda_search(F, B, Y, lams):
    """Leave-one-out over the k calibration samples for each lambda (what the browser demo does)."""
    k = len(Y); best = None
    for lam in lams:
        e = 0.0
        for i in range(k):
            m = np.arange(k) != i
            dW, mu, off = fit_head(F[m], B[m], Y[m], lam)
            p = B[i] + (F[i] - mu) @ dW + off
            e += float(np.abs(p - Y[i]).sum())
        if best is None or e < best[0]: best = (e, lam)
    return fit_head(F, B, Y, best[1])


def med_ms(fn, reps):
    for _ in range(min(20, reps)): fn()
    t = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); t.append((time.perf_counter() - t0) * 1000)
    q1, m, q3 = np.percentile(t, [25, 50, 75])
    return dict(median=round(float(m), 4), q1=round(float(q1), 4), q3=round(float(q3), 4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=os.path.join(ROOT, "laptop_res"), help="scratch folder for the ONNX files")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "cost"))
    ap.add_argument("--tag", default="laptop")
    ap.add_argument("--note", default="")
    ap.add_argument("--threads", type=int, nargs="*", default=[1, 4])
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--runs", type=int, default=500)
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--skip-export", action="store_true", help="only time the shipped M2 model (no torch needed)")
    a = ap.parse_args()
    import onnxruntime as ort
    os.makedirs(a.out, exist_ok=True)
    info = dict(cpu=cpu_name(), ram_gb=ram_gb(), os=platform.platform(), python=platform.python_version(),
                onnxruntime=ort.__version__, batch=1, input=f"1x3x{a.size}x{a.size}", warmup=a.warmup,
                runs=a.runs, threads=a.threads, note=a.note, rows=[])
    print("CPU:", info["cpu"], "| RAM GB:", info["ram_gb"], "| onnxruntime", ort.__version__, flush=True)

    # ---------------------------------------------------------------- 1) models to time
    models = []
    if not a.skip_export:
        try:
            import torch
            from m1_m2 import export_one, load_ckpt, count_params_macs
            torch.set_num_threads(max(1, os.cpu_count() or 1))
            for key, recipe, tag in (("m0", "w8a32", "m0"), ("m1", "minmax", "m1")):
                ns = SimpleNamespace(res=a.res, size=a.size, force=True, random_weights=True, quant=recipe,
                                     n_calib=64)
                stem = export_one(key, 0, 0, ns, None)
                model, _ = load_ckpt(a.res, key, 0, 0, random_weights=True)
                params, macs = count_params_macs(model, a.size)
                head = np.load(stem + "_head.npz")
                fp32 = ("M0 baseline (MobileNetV3-Small, FP32)" if key == "m0"
                        else "M1 strong reference (ResNet-18, FP32)")
                int8 = ("M2 ours (MobileNetV3-Small, INT8 weights W8A32)" if key == "m0"
                        else "ResNet-18 INT8 (W8A8 static)")
                models.append((fp32, key, "fp32", stem + "_fp32.onnx", head["W"], head["b"], params, macs))
                models.append((int8, key, "int8", stem + "_int8.onnx", head["W"], head["b"], params, macs))
        except ImportError as e:
            print("torch/torchvision not installed, timing only the shipped M2 model:", e)
    shipped = os.path.join(ROOT, "docs", "models", "m2_backbone_int8.onnx")
    if os.path.exists(shipped):
        h = json.load(open(os.path.join(ROOT, "docs", "models", "m2_head.json")))
        W = np.array(h["W"], np.float32).reshape(2, -1) if np.size(h["W"]) == 2 * h["dim"] else None
        b = np.array(h.get("b", [0, 0]), np.float32)
        if W is None: W = np.zeros((2, h["dim"]), np.float32)
        models.append(("M2 trained backbone shipped with the demo (INT8 weights)", "m0", "int8_demo",
                       shipped, W, b, None, None))

    for name, key, prec, path, W, b, params, macs in models:
        row = dict(model=name, key=key, precision=prec, params=None if params is None else int(params),
                   macs=None if macs is None else int(macs),
                   onnx_size_mb=round((os.path.getsize(path) + W.nbytes + b.nbytes) / 1e6, 3))
        for th in a.threads:
            row[f"latency_ms_{th}thread"] = latency(path, W, b, a.size, th, a.warmup, a.runs)
        info["rows"].append(row)
        print(json.dumps(row), flush=True)
    json.dump(info, open(os.path.join(a.out, f"cost_{a.tag}.json"), "w"), indent=1)

    # ---------------------------------------------------------------- 2) calibration step of M2
    m2 = next((m for m in models if m[2] == "int8" and m[1] == "m0"), None) or \
        next((m for m in models if m[2] == "int8_demo"), None)
    rng = np.random.default_rng(0)
    cal = dict(cpu=info["cpu"], os=info["os"], onnxruntime=ort.__version__, model=m2[0] if m2 else None,
               note=a.note, results={})
    if m2:
        s = session(m2[3], 1)
        for k in (9, 16):
            frames = [rng.standard_normal((1, 3, a.size, a.size)).astype(np.float32) for _ in range(k)]
            feats = lambda: np.concatenate([s.run(None, {"image": x})[0] for x in frames])
            F = feats().astype(np.float64)
            B = rng.normal(0, 0.2, (k, 2)); Y = B + rng.normal(0, 0.05, (k, 2))
            r = dict(features_k_frames_ms=med_ms(feats, 50),
                     fit_fixed_lambda_ms=med_ms(lambda: fit_head(F, B, Y, 1000.0), 1000),
                     fit_lambda_search_ms=med_ms(lambda: fit_with_lambda_search(F, B, Y, [1, 10, 100, 1e3, 1e4, 1e5]), 100))
            r["total_fixed_lambda_ms"] = round(r["features_k_frames_ms"]["median"] + r["fit_fixed_lambda_ms"]["median"], 3)
            r["total_lambda_search_ms"] = round(r["features_k_frames_ms"]["median"] + r["fit_lambda_search_ms"]["median"], 3)
            cal["results"][f"k{k}"] = r
            print(f"calibration k={k}: features {r['features_k_frames_ms']['median']:.2f} ms + fit "
                  f"{r['fit_fixed_lambda_ms']['median']:.3f} ms (fixed lambda) / "
                  f"{r['fit_lambda_search_ms']['median']:.2f} ms (lambda search) = total "
                  f"{r['total_fixed_lambda_ms']:.2f} / {r['total_lambda_search_ms']:.2f} ms", flush=True)
        cal["user_time_note"] = ("browser prototype shows each of the 9 dots for 1.7 s (docs/js/demo.js calibMs), "
                                 "about 15 s of looking at dots; design value, not measured")
    json.dump(cal, open(os.path.join(a.out, f"calib_time_{a.tag}.json"), "w"), indent=1)

    # ---------------------------------------------------------------- summary
    print("\n=== Summary for the paper ===")
    print(f"CPU: {info['cpu']}, RAM {info['ram_gb']} GB, {info['os']}, ONNX Runtime {ort.__version__}")
    for r in info["rows"]:
        lat = " | ".join(f"{t} thr: {r[f'latency_ms_{t}thread']['median']:.2f} ms "
                         f"[{r[f'latency_ms_{t}thread']['q1']:.2f}-{r[f'latency_ms_{t}thread']['q3']:.2f}]"
                         for t in a.threads)
        print(f"{r['model']}: {r['onnx_size_mb']:.2f} MB | {lat}")
    print("wrote", os.path.join(a.out, f"cost_{a.tag}.json"), "and", os.path.join(a.out, f"calib_time_{a.tag}.json"))
