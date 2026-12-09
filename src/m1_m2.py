"""Item 3: personalization, INT8 compression (M2), cost measurement, final tables.

Models (final paper wording)
  M0  baseline          MobileNetV3-Small, person-independent, FP32           (train_m0.py --arch mnv3s)
  M1  strong reference  ResNet-18, person-independent, FP32                   (train_m0.py --arch resnet18)
  M2  ours              M0 backbone quantized to INT8 (ONNX Runtime, static PTQ)
                        + small FP32 head personalized on the device from k calibration samples

Every model is split into a BACKBONE (image -> feature vector) and a HEAD (the last Linear
layer, feature -> pitch, yaw). The backbone of M2 is INT8 and never changes; only the head
side is adapted to a new person, which is cheap, private and runs in milliseconds.

Personalization methods (all closed-form, no gradient steps; every lambda is chosen on the
VALIDATION person of the fold, never on the test person):
  offset : add a constant correction = mean residual (y - base prediction) on the k samples,
           shrunk towards 0: sum(residual) / (k + lambda)
  affine : offset + a 2x2 linear correction of the predicted (pitch, yaw), ridge towards identity
  head   : offset + a change of the last layer's weights, ridge regression of the residual on the
           backbone features. This is "fine-tune the last layer with an L2 penalty that keeps it
           close to the trained head", solved in closed form (kernel form, since k << feature dim).
Protocol: for each test person, draw k calibration images at random (R draws), adapt,
evaluate on all the OTHER images of that person. k = 0 means no personalization.

Modes
  export    : ONNX backbone (FP32 + INT8 static PTQ) + head weights for each checkpoint
  features  : run a backbone variant on the val and test person of each fold, save features
  calib     : personalization experiments -> one JSON per (variant, seed, fold)
  bench     : parameters, MACs, file size and CPU latency (median + IQR) of M0, M1, M2
  summary   : Table 2 (M0/M1/M2), Table 3 (ablations), figures, H1/H2 verdicts

Variants (backbone, precision):  m0_fp32 (M0), m0_int8 (M2 backbone), m1_fp32 (M1), m1_int8 (extra)

Dataset: A. Bulling, MPIIFaceGaze, DaRUS, 2023, doi:10.18419/DARUS-3240; Zhang et al., CVPRW 2017.
"""
import argparse, glob, json, os, platform, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gaze_utils import PERSONS, angular_error_deg
from make_splits_and_stats import lopo_folds

ARCH = {"m0": "mnv3s", "m1": "resnet18"}
CKPT_DIR = {"m0": "m0_final", "m1": "m1_ref"}      # sub-folders of --res written by train_m0.py
KS = [0, 1, 3, 5, 9, 16]
METHODS = ["offset", "affine", "head"]
LAMBDAS = {"offset": [0.0, 0.5, 1, 2, 4, 8],
           "affine": [0.01, 0.1, 1, 10, 100, 1000],
           "head": [0.1, 1, 10, 100, 1000, 1e4, 1e5]}
CROP = 120  # eval crop of the 128 px stored faces, same as train_m0.to_input


# ======================================================================= model split
def split_model(model, arch):
    """Return (backbone, head). backbone(x) -> features, head(features) -> (pitch, yaw)."""
    import torch.nn as nn
    if arch == "mnv3s":
        # features -> avgpool -> Linear(576,1024) -> Hardswish -> Dropout -> [head] Linear(1024,2)
        backbone = nn.Sequential(model.features, model.avgpool, nn.Flatten(1),
                                 model.classifier[0], model.classifier[1], model.classifier[2])
        return backbone, model.classifier[3]
    if arch == "resnet18":
        body = nn.Sequential(*[c for n, c in model.named_children() if n != "fc"])  # ... avgpool
        return nn.Sequential(body, nn.Flatten(1)), model.fc
    raise ValueError(arch)


def load_ckpt(res, model_key, seed, fold, random_weights=False):
    import torch
    from train_m0 import build_model
    arch = ARCH[model_key]
    m = build_model(arch, pretrained=False)
    if not random_weights:
        path = os.path.join(res, CKPT_DIR[model_key], f"seed{seed}", f"fold{fold:02d}.pt")
        m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval(), arch


def preprocess(x_uint8, size):
    """Same eval preprocessing as train_m0.to_input (centre crop 120 px, resize, ImageNet norm)."""
    import torch
    from train_m0 import to_input
    return to_input(x_uint8, size, torch.device("cpu"), False).numpy().astype(np.float32)


# ======================================================================= export
class _Reader:
    """Calibration data for static INT8 quantization: training-person images only."""
    def __init__(self, X, size, name, bs=32):
        self.batches = [preprocess(X[i:i + bs], size) for i in range(0, len(X), bs)]
        self.name, self.i = name, 0

    def get_next(self):
        if self.i >= len(self.batches): return None
        self.i += 1
        return {self.name: self.batches[self.i - 1]}


def export_one(model_key, seed, fold, a, data=None):
    import torch
    from onnxruntime.quantization import (quantize_static, QuantFormat, QuantType, CalibrationMethod)
    from onnxruntime.quantization.shape_inference import quant_pre_process
    out = os.path.join(a.res, "onnx", model_key, f"seed{seed}")
    os.makedirs(out, exist_ok=True)
    stem = os.path.join(out, f"fold{fold:02d}")
    if os.path.exists(stem + "_int8.onnx") and not a.force:
        return stem
    model, arch = load_ckpt(a.res, model_key, seed, fold, a.random_weights)
    backbone, head = split_model(model, arch)
    backbone.eval()
    np.savez(stem + "_head.npz", W=head.weight.detach().numpy(), b=head.bias.detach().numpy())
    dummy = torch.zeros(1, 3, a.size, a.size)
    kw = dict(input_names=["image"], output_names=["feat"], opset_version=17,
              dynamic_axes={"image": {0: "n"}, "feat": {0: "n"}})
    try:
        torch.onnx.export(backbone, dummy, stem + "_fp32.onnx", dynamo=False, **kw)
    except TypeError:  # older torch without the dynamo argument
        torch.onnx.export(backbone, dummy, stem + "_fp32.onnx", **kw)
    # check: ONNX FP32 == PyTorch
    import onnxruntime as ort
    x = np.random.default_rng(0).standard_normal((4, 3, a.size, a.size)).astype(np.float32)
    s = ort.InferenceSession(stem + "_fp32.onnx", providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = backbone(torch.from_numpy(x)).numpy()
    diff = float(np.abs(s.run(None, {"image": x})[0] - ref).max())
    assert diff < 1e-3, f"ONNX export mismatch {diff}"
    # INT8 static post-training quantization (weights per-channel INT8, activations UINT8)
    quant_pre_process(stem + "_fp32.onnx", stem + "_prep.onnx", skip_symbolic_shape=True)
    if data is not None:
        rng = np.random.default_rng(1000 + seed * 100 + fold)
        Xtr, _ = data.arrays(lopo_folds()[fold]["train"])
        Xcal = Xtr[np.sort(rng.choice(len(Xtr), min(a.n_calib, len(Xtr)), replace=False))]
    else:  # --random-weights (latency only): calibration ranges do not change speed
        Xcal = np.random.default_rng(0).integers(0, 255, (64, 128, 128, 3), dtype=np.uint8)
    recipe = a.quant
    if recipe == "auto":  # the recipe --mode qsweep picked on the validation person
        recipe = json.load(open(os.path.join(a.res, "qsweep", f"{model_key}_seed0_fold00", "qsweep.json")))["best_by_val"]
    if arch == "resnet18" and recipe != "w8a32" and recipe in MIX_BLOCKS:
        recipe = "minmax"  # block names are MobileNetV3-specific
    quantize_backbone(stem + "_prep.onnx", stem + "_int8.onnx", Xcal, a.size, recipe)
    with open(stem + "_int8_recipe.txt", "w") as fh:
        fh.write(recipe)
    os.remove(stem + "_prep.onnx")
    print(f"exported {model_key} seed {seed} fold {fold}: fp32-vs-torch max diff {diff:.1e}", flush=True)
    return stem


# ======================================================================= INT8 recipes
# Static PTQ recipes compared in --mode qsweep (chosen on the validation person, never the test person).
#   minmax     : all ops quantized, MinMax ranges (first version; MobileNetV3 lost ~5 deg with it)
#   percentile : ranges clipped at the 99.999th percentile (ignores rare outlier activations)
#   entropy    : KL-divergence ranges (TensorRT-style)
#   convonly   : only Conv/Gemm are quantized; Add/Mul/HardSwish/HardSigmoid (SE blocks) stay FP32
#   lastfp32   : like minmax, but the last Linear(576,1024)+Hardswish stays FP32, so the 1024-d
#                feature given to the personalized head is not rounded to 256 levels
#   pct_last   : percentile + lastfp32
#   conv_last  : convonly + lastfp32
#   pct_conv_last : percentile + convonly + lastfp32
#   dynamic    : weight-only INT8 (activations quantized on the fly per batch, no calibration)
#   mix2 / mix3 / mix4 : MinMax INT8 everywhere except the blocks that --mode qdiag found sensitive,
#                which stay FP32 (mixed precision): mix2 = b00,b01; mix3 = + b03; mix4 = + b07.
#                These early blocks hold very few weights, so the model stays about as small.
#   w8a32      : weight-only INT8 (W8A32). Every Conv/Gemm weight is stored as per-channel symmetric INT8
#                plus an FP32 scale and a DequantizeLinear node; activations stay FP32. qdiag showed that
#                rounding the weights costs nothing (5.76 vs 5.80 deg) while rounding activations costs ~5 deg.
MIX_BLOCKS = {"mix2": ["b00", "b01"], "mix3": ["b00", "b01", "b03"], "mix4": ["b00", "b01", "b03", "b07"]}
QUANT_RECIPES = ["minmax", "percentile", "entropy", "convonly", "lastfp32", "pct_last", "conv_last",
                 "pct_conv_last", "dynamic", "mix2", "mix3", "mix4", "w8a32"]


def _last_nodes(path):
    """Names of the final Gemm/MatMul and the activation after it (empty for ResNet-18)."""
    import onnx
    g = onnx.load(path).graph
    names = []
    lin = [n for n in g.node if n.op_type in ("Gemm", "MatMul")]
    if lin:
        names.append(lin[-1].name)
        out = lin[-1].output[0]
        names += [n.name for n in g.node if out in n.input and n.op_type in ("HardSwish", "Relu")]
    return names


def weight_only_int8(src, out):
    """W8A32: replace each Conv/Gemm weight initializer W by INT8 Wq (per output channel, symmetric)
    -> DequantizeLinear(Wq, scale, axis 0). The file stores INT8 weights (about 4x smaller);
    ONNX Runtime rebuilds FP32 weights once when the session starts, so compute stays FP32."""
    import onnx
    from onnx import numpy_helper, helper
    m = onnx.load(src)
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    new_nodes = []
    for node in g.node:
        if node.op_type in ("Conv", "Gemm") and len(node.input) > 1 and node.input[1] in inits:
            wname = node.input[1]
            if node.op_type == "Gemm":
                tb = [a_.i for a_ in node.attribute if a_.name == "transB"]
                if not (tb and tb[0] == 1):
                    continue  # weight not laid out as [out, in]
            W = numpy_helper.to_array(inits[wname]).astype(np.float32)
            sc = np.abs(W.reshape(W.shape[0], -1)).max(1) / 127.0
            sc = np.where(sc > 0, sc, 1e-12).astype(np.float32)
            Wq = np.clip(np.round(W / sc.reshape(-1, *([1] * (W.ndim - 1)))), -127, 127).astype(np.int8)
            g.initializer.remove(inits[wname])
            g.initializer.extend([numpy_helper.from_array(Wq, wname + "_q"),
                                  numpy_helper.from_array(sc, wname + "_scale"),
                                  numpy_helper.from_array(np.zeros_like(Wq[:, 0].reshape(-1) if W.ndim == 2 else
                                                                        Wq.reshape(W.shape[0], -1)[:, 0]),
                                                          wname + "_zp")])
            new_nodes.append(helper.make_node("DequantizeLinear", [wname + "_q", wname + "_scale", wname + "_zp"],
                                              [wname], name=wname + "_dq", axis=0))
    nodes = list(g.node)
    del g.node[:]
    g.node.extend(new_nodes + nodes)
    onnx.checker.check_model(m)
    onnx.save(m, out)


def quantize_backbone(prep, out, Xcal, size, recipe="minmax"):
    from onnxruntime.quantization import (quantize_static, quantize_dynamic, QuantFormat, QuantType,
                                          CalibrationMethod)
    if recipe == "w8a32":
        weight_only_int8(prep, out)
        return
    if recipe == "dynamic":
        quantize_dynamic(prep, out, per_channel=True, weight_type=QuantType.QInt8)
        return
    method = {"percentile": CalibrationMethod.Percentile, "pct_last": CalibrationMethod.Percentile,
              "pct_conv_last": CalibrationMethod.Percentile,
              "entropy": CalibrationMethod.Entropy}.get(recipe, CalibrationMethod.MinMax)
    kw = {}
    if recipe in ("convonly", "conv_last", "pct_conv_last"):
        kw["op_types_to_quantize"] = ["Conv", "Gemm", "MatMul"]
    if recipe in ("lastfp32", "pct_last", "conv_last", "pct_conv_last"):
        kw["nodes_to_exclude"] = _last_nodes(prep)
    if recipe in MIX_BLOCKS:
        import onnx
        kw["nodes_to_exclude"] = [n.name for n in onnx.load(prep).graph.node
                                  if _block_of(n.name) in MIX_BLOCKS[recipe]]
    extra = {"CalibPercentile": 99.999} if method == CalibrationMethod.Percentile else {}
    quantize_static(prep, out, _Reader(Xcal, size, "image"), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=method, extra_options=extra, **kw)


def qsweep(a, data):
    """Try every INT8 recipe on one (model, seed, fold); report error without personalization on the
    validation and test person, size and 1-thread latency. Pick the recipe by the VALIDATION error."""
    import torch, onnxruntime as ort
    from onnxruntime.quantization.shape_inference import quant_pre_process
    key, seed, fold = a.models[0], a.seeds[0], a.folds[0]
    out = os.path.join(a.res, "qsweep", f"{key}_seed{seed}_fold{fold:02d}")
    os.makedirs(out, exist_ok=True)
    model, arch = load_ckpt(a.res, key, seed, fold)
    backbone, head = split_model(model, arch)
    W, b = head.weight.detach().numpy(), head.bias.detach().numpy()
    fp32 = os.path.join(out, "fp32.onnx")
    torch.onnx.export(backbone.eval(), torch.zeros(1, 3, a.size, a.size), fp32, input_names=["image"],
                      output_names=["feat"], opset_version=17, dynamic_axes={"image": {0: "n"}, "feat": {0: "n"}},
                      dynamo=False)
    prep = os.path.join(out, "prep.onnx")
    quant_pre_process(fp32, prep, skip_symbolic_shape=True)
    f = lopo_folds()[fold]
    rng = np.random.default_rng(1000 + seed * 100 + fold)
    Xtr, _ = data.arrays(f["train"])
    Xcal = Xtr[np.sort(rng.choice(len(Xtr), min(a.n_calib, len(Xtr)), replace=False))]
    sets = {r: data.arrays(f[r]) for r in ("val", "test")}

    def evaluate(path):
        e = {}
        for r, (X, Y) in sets.items():
            P = run_backbone(path, X, a.size) @ W.T + b
            e[r] = float(angular_error_deg(P, Y).mean())
        so = session_options(path, 1)
        s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        x = preprocess(Xcal[:1], a.size)
        for _ in range(30): s.run(None, {"image": x})
        t = []
        for _ in range(300):
            t0 = time.perf_counter(); s.run(None, {"image": x}); t.append((time.perf_counter() - t0) * 1e3)
        e["size_mb"] = os.path.getsize(path) / 1e6 + (W.size + b.size) * 4 / 1e6
        e["latency_ms"] = float(np.median(t))
        return e

    rows = {"fp32": evaluate(fp32)}
    print(f"fp32: val {rows['fp32']['val']:.2f} | test {rows['fp32']['test']:.2f} | "
          f"{rows['fp32']['size_mb']:.2f} MB | {rows['fp32']['latency_ms']:.2f} ms", flush=True)
    for r in (a.recipes or QUANT_RECIPES):
        path = os.path.join(out, f"int8_{r}.onnx")
        try:
            quantize_backbone(prep, path, Xcal, a.size, r)
            rows[r] = evaluate(path)
        except Exception as ex:  # keep going if one recipe is not supported by this onnxruntime
            print(f"{r}: FAILED {type(ex).__name__}: {ex}", flush=True); continue
        print(f"{r}: val {rows[r]['val']:.2f} | test {rows[r]['test']:.2f} | "
              f"{rows[r]['size_mb']:.2f} MB | {rows[r]['latency_ms']:.2f} ms", flush=True)
    ok = [r for r in rows if r != "fp32"]
    best = min(ok, key=lambda r: rows[r]["val"])
    json.dump(dict(model=key, seed=seed, fold=fold, rows=rows, best_by_val=best),
              open(os.path.join(out, "qsweep.json"), "w"), indent=1)
    print(f"\nBEST recipe by validation error: {best}  (val {rows[best]['val']:.2f}, "
          f"FP32 val {rows['fp32']['val']:.2f})", flush=True)


def _block_of(name):
    """MobileNetV3-Small ONNX node name -> block label (b00..b12 = features.N, 'cls' = Linear+Hardswish)."""
    parts = name.split("/")
    if len(parts) > 2 and parts[1] == "0" and parts[2].startswith("0."):
        return "b%02d" % int(parts[2].split(".")[1])
    if len(parts) > 1 and parts[1] in ("3", "4"):
        return "cls"
    return None


def qdiag(a, data):
    """Why does INT8 hurt? On one (model, seed, fold), report validation/test error for:
      A  weight-only INT8 simulated in PyTorch (activations stay FP32)
      B  only ONE block quantized at a time (static MinMax), to find the sensitive blocks
      C  INT8 backbone + FP32 head re-fitted (ridge) on INT8 features of training people"""
    import torch, onnx
    from onnxruntime.quantization import quantize_static, QuantFormat, QuantType, CalibrationMethod
    from onnxruntime.quantization.shape_inference import quant_pre_process
    key, seed, fold = a.models[0], a.seeds[0], a.folds[0]
    out = os.path.join(a.res, "qsweep", f"{key}_seed{seed}_fold{fold:02d}")
    os.makedirs(out, exist_ok=True)
    f = lopo_folds()[fold]
    sets = {r: data.arrays(f[r]) for r in ("val", "test")}
    rng = np.random.default_rng(1000 + seed * 100 + fold)
    Xtr, Ytr = data.arrays(f["train"])
    Xcal = Xtr[np.sort(rng.choice(len(Xtr), min(a.n_calib, len(Xtr)), replace=False))]
    idx_fit = np.sort(np.random.default_rng(7).choice(len(Xtr), min(4000, len(Xtr)), replace=False))
    report = {}

    # ---- A: weight-only fake quantization in PyTorch
    def torch_err(model):
        bb, hd = split_model(model, ARCH[key]); bb.eval()
        e = {}
        with torch.no_grad():
            for r, (X, Y) in sets.items():
                P = np.concatenate([hd(bb(torch.from_numpy(preprocess(X[i:i + 256], a.size)))).numpy()
                                    for i in range(0, len(X), 256)])
                e[r] = float(angular_error_deg(P, Y).mean())
        return e
    model, arch = load_ckpt(a.res, key, seed, fold)
    report["A_fp32_torch"] = torch_err(model)
    for mode in ("per_channel", "per_tensor"):
        m, _ = load_ckpt(a.res, key, seed, fold)
        with torch.no_grad():
            for mod in m.modules():
                if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear)) and mod is not split_model(m, arch)[1]:
                    w = mod.weight
                    if mode == "per_channel":
                        s = w.abs().flatten(1).max(1)[0].clamp_min(1e-12) / 127
                        s = s.view(-1, *([1] * (w.dim() - 1)))
                    else:
                        s = w.abs().max().clamp_min(1e-12) / 127
                    w.copy_((w / s).round().clamp(-127, 127) * s)
        report[f"A_weights_int8_{mode}"] = torch_err(m)
        print(f"A weight-only INT8 ({mode}): val {report[f'A_weights_int8_{mode}']['val']:.2f} | "
              f"test {report[f'A_weights_int8_{mode}']['test']:.2f}   (FP32 val "
              f"{report['A_fp32_torch']['val']:.2f} | test {report['A_fp32_torch']['test']:.2f})", flush=True)

    # ---- B: one block at a time
    backbone, head = split_model(model, arch)
    W, b = head.weight.detach().numpy(), head.bias.detach().numpy()
    fp32, prep = os.path.join(out, "fp32.onnx"), os.path.join(out, "prep.onnx")
    torch.onnx.export(backbone.eval(), torch.zeros(1, 3, a.size, a.size), fp32, input_names=["image"],
                      output_names=["feat"], opset_version=17, dynamic_axes={"image": {0: "n"}, "feat": {0: "n"}},
                      dynamo=False)
    quant_pre_process(fp32, prep, skip_symbolic_shape=True)
    nodes = [n.name for n in onnx.load(prep).graph.node]
    blocks = sorted({_block_of(n) for n in nodes if _block_of(n)})
    X, Y = sets["val"]
    for blk in blocks:
        path = os.path.join(out, f"only_{blk}.onnx")
        quantize_static(prep, path, _Reader(Xcal, a.size, "image"), quant_format=QuantFormat.QDQ,
                        per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        calibrate_method=CalibrationMethod.MinMax,
                        nodes_to_quantize=[n for n in nodes if _block_of(n) == blk])
        e = float(angular_error_deg(run_backbone(path, X, a.size) @ W.T + b, Y).mean())
        report[f"B_only_{blk}"] = {"val": e}
        print(f"B only {blk} quantized: val {e:.2f}", flush=True)
        os.remove(path)

    # ---- C: refit the FP32 head on INT8 features of training people
    full = os.path.join(out, "int8_minmax_full.onnx")
    quantize_static(prep, full, _Reader(Xcal, a.size, "image"), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax)
    for tag, path in (("fp32", fp32), ("int8", full)):
        Ftr = run_backbone(path, Xtr[idx_fit], a.size)
        Fv, Ft = run_backbone(path, sets["val"][0], a.size), run_backbone(path, sets["test"][0], a.size)
        mu = Ftr.mean(0)
        best = None
        for lam in (1e-2, 1e-1, 1, 10, 100):
            A_ = np.c_[Ftr - mu, np.ones(len(Ftr))]
            R = lam * np.eye(A_.shape[1]); R[-1, -1] = 0
            Wr = np.linalg.solve(A_.T @ A_ + R, A_.T @ Ytr[idx_fit])
            pv = np.c_[Fv - mu, np.ones(len(Fv))] @ Wr
            ev = float(angular_error_deg(pv, sets["val"][1]).mean())
            if best is None or ev < best[0]:
                pt = np.c_[Ft - mu, np.ones(len(Ft))] @ Wr
                best = (ev, float(angular_error_deg(pt, sets["test"][1]).mean()), lam)
        report[f"C_refit_head_{tag}"] = {"val": best[0], "test": best[1], "lambda": best[2]}
        print(f"C {tag} backbone + head re-fitted on training features: val {best[0]:.2f} | test {best[1]:.2f}",
              flush=True)
    json.dump(report, open(os.path.join(out, "qdiag.json"), "w"), indent=1)
    print("wrote", os.path.join(out, "qdiag.json"))


# ======================================================================= features
def session_options(path, threads=0):
    """ONNX Runtime options. For weight-only INT8 models (DequantizeLinear on weights, no QuantizeLinear)
    QDQ handling is switched off so ONNX Runtime folds the weights back to FP32 once at load time."""
    import onnxruntime as ort, onnx
    so = ort.SessionOptions()
    if threads: so.intra_op_num_threads = threads
    ops = {n.op_type for n in onnx.load(path, load_external_data=False).graph.node}
    if "DequantizeLinear" in ops and "QuantizeLinear" not in ops:
        so.add_session_config_entry("session.disable_quant_qdq", "1")
    return so


def run_backbone(path, X, size, bs=256, threads=0):
    import onnxruntime as ort
    so = session_options(path, threads)
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    return np.concatenate([s.run(None, {"image": preprocess(X[i:i + bs], size)})[0]
                           for i in range(0, len(X), bs)])


def features_one(variant, seed, fold, a, data):
    model_key, prec = variant.split("_")
    out = os.path.join(a.res, "features", variant, f"seed{seed}")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"fold{fold:02d}.npz")
    if os.path.exists(path) and not a.force:
        return
    stem = os.path.join(a.res, "onnx", model_key, f"seed{seed}", f"fold{fold:02d}")
    h = np.load(stem + "_head.npz")
    f = lopo_folds()[fold]
    res = {}
    for role in ("val", "test"):
        X, Y = data.arrays(f[role])
        F = run_backbone(f"{stem}_{prec}.onnx", X, a.size)
        res[f"{role}_F"] = F.astype(np.float32)
        res[f"{role}_base"] = (F @ h["W"].T + h["b"]).astype(np.float32)
        res[f"{role}_Y"] = Y
    np.savez(path, **res)
    e = angular_error_deg(res["test_base"], res["test_Y"]).mean().item()
    print(f"features {variant} seed {seed} fold {fold}: test error without personalization {e:.2f} deg",
          flush=True)


# ======================================================================= personalization
def fit_predict(method, lam, Fc, Bc, Yc, Fq, Bq, lam_b=0.0):
    """Fit on calibration (features Fc, base preds Bc, labels Yc); predict for query (Fq, Bq).
    All methods = a shrunk mean offset + (for affine/head) a ridge linear correction fitted on
    the centred calibration data. lam_b shrinks the offset towards 0 (chosen for 'offset' first)."""
    k = len(Yc)
    R = Yc - Bc                                    # residual the head should learn
    if method == "offset":
        return Bq + R.sum(0) / (k + lam)           # lam = 0 -> plain mean offset
    off = R.sum(0) / (k + lam_b)
    Rc = R - R.mean(0)
    if method == "affine":                         # y = b + (A - I)(b - mean b) + offset, ridge on (A - I)
        mu_b = Bc.mean(0); Bcc = Bc - mu_b
        D = np.linalg.solve(Bcc.T @ Bcc + lam * np.eye(2), Bcc.T @ Rc)       # (2,2)
        return Bq + (Bq - mu_b) @ D + off
    if method == "head":                           # ridge of the residual on the features (kernel form)
        mu_f = Fc.mean(0); Fcc = Fc - mu_f
        alpha = np.linalg.solve(Fcc @ Fcc.T + lam * np.eye(k), Rc)          # (k,2)
        W = Fcc.T @ alpha                                                    # (dim,2) change of the head
        return Bq + (Fq - mu_f) @ W + off
    raise ValueError(method)


def person_error(method, lam, F, B, Y, k, draws, rng, lam_b=0.0):
    """Mean angular error on the non-calibration images, averaged over `draws` random draws."""
    if k == 0:
        return float(angular_error_deg(B, Y).mean())
    errs = []
    for _ in range(draws):
        idx = rng.choice(len(Y), k, replace=False)
        rest = np.setdiff1d(np.arange(len(Y)), idx)
        P = fit_predict(method, lam, F[idx].astype(np.float64), B[idx].astype(np.float64),
                        Y[idx].astype(np.float64), F[rest].astype(np.float64), B[rest].astype(np.float64), lam_b)
        errs.append(float(angular_error_deg(P, Y[rest]).mean()))
    return float(np.mean(errs))


def calib_one(variant, seed, fold, a):
    out = os.path.join(a.res, "calib", variant, f"seed{seed}")
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"fold{fold:02d}.json")
    if os.path.exists(path) and not a.force:
        return
    d = np.load(os.path.join(a.res, "features", variant, f"seed{seed}", f"fold{fold:02d}.npz"))
    res = dict(variant=variant, seed=seed, fold=fold, test_person=PERSONS[fold],
               val_person=lopo_folds()[fold]["val"][0], draws=a.draws, results={})
    lam_off = {}
    for method in METHODS:                      # "offset" first: its lambda is reused as lam_b
        for k in KS:
            if k == 0:
                e = person_error(method, 0, d["test_F"], d["test_base"], d["test_Y"], 0, 1, None)
                res["results"][f"{method}_k0"] = dict(test_err=e, lam=None)
                continue
            # 1) choose lambda on the VALIDATION person (fixed seed so all lambdas see the same draws)
            val = {}
            for lam in LAMBDAS[method]:
                rng = np.random.default_rng(seed * 10_000 + fold * 100 + k)
                val[lam] = person_error(method, lam, d["val_F"], d["val_base"], d["val_Y"], k, a.draws, rng,
                                        lam_off.get(k, 0.0))
            lam = min(val, key=val.get)
            if method == "offset": lam_off[k] = lam
            # 2) evaluate on the TEST person with that lambda
            rng = np.random.default_rng(seed * 10_000 + fold * 100 + k + 50)
            e = person_error(method, lam, d["test_F"], d["test_base"], d["test_Y"], k, a.draws, rng,
                             lam_off.get(k, 0.0))
            res["results"][f"{method}_k{k}"] = dict(test_err=e, lam=lam, lam_offset=lam_off.get(k, 0.0),
                                                    val_err=val[lam])
    json.dump(res, open(path, "w"), indent=1)
    print(f"calib {variant} seed {seed} fold {fold}: k0 {res['results']['head_k0']['test_err']:.2f} | "
          + " | ".join(f"{m} k9 {res['results'][f'{m}_k9']['test_err']:.2f}" for m in METHODS), flush=True)


# ======================================================================= cost
def count_params_macs(model, size):
    import torch, torch.nn as nn
    macs = []

    def hook(mod, inp, out):
        if isinstance(mod, nn.Conv2d):
            k = mod.kernel_size[0] * mod.kernel_size[1]
            macs.append(out.numel() * (mod.in_channels // mod.groups) * k)
        elif isinstance(mod, nn.Linear):
            macs.append(out.numel() * mod.in_features)
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        model(torch.zeros(1, 3, size, size))
    for h in hs: h.remove()
    return sum(p.numel() for p in model.parameters()), sum(macs)


def latency(path, head, size, threads, warmup, runs):
    """Batch 1, one image: backbone in ONNX Runtime + head in numpy. Returns ms list."""
    import onnxruntime as ort
    so = session_options(path, threads)
    so.inter_op_num_threads = 1
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).standard_normal((1, 3, size, size)).astype(np.float32)
    W, b = head["W"], head["b"]
    for _ in range(warmup):
        s.run(None, {"image": x}) [0] @ W.T + b
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        s.run(None, {"image": x})[0] @ W.T + b
        t.append((time.perf_counter() - t0) * 1000)
    return np.array(t)


def bench(a):
    import onnxruntime as ort
    rows = []
    for name, key, prec in (("M0 baseline (MobileNetV3-Small, FP32)", "m0", "fp32"),
                            ("M1 strong reference (ResNet-18, FP32)", "m1", "fp32"),
                            ("M2 ours (MobileNetV3-Small INT8 + personalized head)", "m0", "int8"),
                            ("extra: ResNet-18 INT8", "m1", "int8")):
        stem = os.path.join(a.res, "onnx", key, f"seed{a.bench_seed}", f"fold{a.bench_fold:02d}")
        if not os.path.exists(f"{stem}_{prec}.onnx"):
            print("missing", f"{stem}_{prec}.onnx", "(run --mode export first)"); continue
        model, arch = load_ckpt(a.res, key, a.bench_seed, a.bench_fold, random_weights=True)
        params, macs = count_params_macs(model, a.size)
        head = np.load(stem + "_head.npz")
        size_mb = (os.path.getsize(f"{stem}_{prec}.onnx") + head["W"].nbytes + head["b"].nbytes) / 1e6
        row = dict(model=name, key=key, precision=prec, params=int(params), macs=int(macs),
                   onnx_size_mb=round(size_mb, 3))
        for th in a.threads:
            t = latency(f"{stem}_{prec}.onnx", head, a.size, th, a.warmup, a.runs)
            q1, med, q3 = np.percentile(t, [25, 50, 75])
            row[f"latency_ms_{th}thread"] = dict(median=round(float(med), 3), q1=round(float(q1), 3),
                                                 q3=round(float(q3), 3), iqr=round(float(q3 - q1), 3))
        rows.append(row)
        print(json.dumps(row), flush=True)
    info = dict(machine=platform.platform(), processor=platform.processor() or platform.machine(),
                python=platform.python_version(), onnxruntime=ort.__version__, batch=1,
                input=f"1x3x{a.size}x{a.size}", warmup=a.warmup, runs=a.runs, threads=a.threads,
                note=a.note, rows=rows)
    os.makedirs(os.path.join(a.res, "cost"), exist_ok=True)
    out = os.path.join(a.res, "cost", f"cost_{a.tag}.json")
    json.dump(info, open(out, "w"), indent=1)
    print("wrote", out)


# ======================================================================= summary
def _load_calib(res, variant):
    R = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(res, "calib", variant, "seed*", "fold*.json")))]
    return R


def _agg(R, key):
    """mean +- std over seeds of the 15-person mean (only seeds with all 15 folds count as final)."""
    seeds = sorted({r["seed"] for r in R})
    per_seed, n_folds = [], []
    for s in seeds:
        e = [r["results"][key]["test_err"] for r in R if r["seed"] == s and key in r["results"]]
        if e: per_seed.append(np.mean(e)); n_folds.append(len(e))
    complete = all(n == 15 for n in n_folds) and len(per_seed) >= 3
    return (float(np.mean(per_seed)) if per_seed else float("nan"),
            float(np.std(per_seed)) if per_seed else float("nan"), len(per_seed), min(n_folds or [0]), complete)


def summary(a):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = os.path.join(a.res, "final"); os.makedirs(out, exist_ok=True)
    V = {v: _load_calib(a.res, v) for v in ("m0_fp32", "m0_int8", "m1_fp32", "m1_int8")}
    if not V["m0_int8"]:
        print("no calib results yet"); return
    # M2's personalization method = best mean VALIDATION error at k = 9 on the m0_int8 variant
    val_k9 = {m: np.mean([r["results"][f"{m}_k9"]["val_err"] for r in V["m0_int8"]]) for m in METHODS}
    best = min(val_k9, key=val_k9.get)
    K = a.k_main
    costs = {}
    cf = sorted(glob.glob(os.path.join(a.res, "cost", "cost_*.json")))
    if cf:
        c = json.load(open(cf[-1] if not a.cost_tag else os.path.join(a.res, "cost", f"cost_{a.cost_tag}.json")))
        th = str(c["threads"][0])
        for r in c["rows"]:
            costs[(r["key"], r["precision"])] = (r["params"], r["macs"], r["onnx_size_mb"],
                                                 r[f"latency_ms_{th}thread"])
        cost_note = f"Latency: {c['processor']} ({c['machine']}), ONNX Runtime {c['onnxruntime']}, batch 1, {th} thread, {c['warmup']} warm-up + {c['runs']} runs, median [IQR]. {c.get('note') or ''}"
    else:
        cost_note = "Cost not measured yet (run --mode bench)."

    def fmt(v, key):
        m, s, n, nf, ok = _agg(V[v], key)
        return f"{m:.2f} ± {s:.2f}" + ("" if ok else f" (prelim.: {n} seed(s), ≥{nf} folds)")

    def cost_cells(key, prec):
        if (key, prec) not in costs: return "–", "–", "–", "–"
        p, mc, mb, lat = costs[(key, prec)]
        return f"{p / 1e6:.2f}", f"{mc / 1e6:.0f}", f"{mb:.2f}", f"{lat['median']:.2f} [{lat['q1']:.2f}–{lat['q3']:.2f}]"

    L = ["# Final results: M0 / M1 / M2 (leave-one-person-out, 15 people)", "",
         f"Angular error in degrees, mean ± std over seeds of the 15-person mean. Personalization uses k = {K} "
         f"calibration images per new person (mean of {V['m0_int8'][0]['draws']} random draws), "
         f"evaluated on that person's other images. M2 personalization method: **{best}** "
         f"(chosen on validation people: " + ", ".join(f"{m} {v:.2f}°" for m, v in val_k9.items()) + ").", "",
         "## Table 2: main comparison", "",
         "| Model | Error, no calibration (°) | Error, k = %d (°) | Params (M) | MACs (M) | Size (MB) | CPU latency ms, median [IQR] |" % K,
         "|---|---|---|---|---|---|---|"]
    rows = [("M0 baseline: MobileNetV3-Small FP32", "m0_fp32", "m0", "fp32"),
            ("M1 strong reference: ResNet-18 FP32", "m1_fp32", "m1", "fp32"),
            ("M2 ours: MobileNetV3-Small INT8 + personalized head", "m0_int8", "m0", "int8")]
    for name, v, key, prec in rows:
        if not V[v]: continue
        L.append(f"| {name} | {fmt(v, f'{best}_k0')} | {fmt(v, f'{best}_k{K}')} | " + " | ".join(cost_cells(key, prec)) + " |")
    rf = os.path.join(a.res, "onnx", "m0", "seed0", "fold00_int8_recipe.txt")
    recipe = open(rf).read().strip() if os.path.exists(rf) else "minmax"
    L += ["", cost_note, "Size = ONNX file of the backbone + FP32 head. MACs counted for conv and linear layers.",
          f"M2 INT8 recipe: {recipe}" + (f" (FP32 blocks: {', '.join(MIX_BLOCKS[recipe])})" if recipe in MIX_BLOCKS else ""), ""]

    # H1 / H2
    e = {v: _agg(V[v], f"{best}_k0")[0] for v in V if V[v]}
    ek = {v: _agg(V[v], f"{best}_k{K}")[0] for v in V if V[v]}
    L += ["## Hypotheses", ""]
    h1a = (e["m0_fp32"] - ek["m0_int8"]) / e["m0_fp32"] * 100
    L.append(f"- H1 (quality): M2 with k = {K} lowers the error of M0 on unseen people by ≥ 15%: "
             f"{e['m0_fp32']:.2f}° → {ek['m0_int8']:.2f}° = {h1a:.1f}% lower → **{'SUPPORTED' if h1a >= 15 else 'NOT SUPPORTED'}**.")
    if "m1_fp32" in e:
        L.append(f"  - M2 vs the strong reference M1 (no calibration, {e['m1_fp32']:.2f}°): M2 is "
                 f"{'more' if ek['m0_int8'] < e['m1_fp32'] else 'less'} accurate by {abs(e['m1_fp32'] - ek['m0_int8']):.2f}°.")
    gain_fp = e["m0_fp32"] - ek["m0_fp32"]
    gain_q = e["m0_fp32"] - ek["m0_int8"]
    kept = gain_q / gain_fp * 100 if gain_fp > 0 else float("nan")
    if ("m1", "fp32") in costs and ("m0", "int8") in costs:
        sz = costs[("m1", "fp32")][2] / costs[("m0", "int8")][2]
        sp = costs[("m1", "fp32")][3]["median"] / costs[("m0", "int8")][3]["median"]
        ok = sz >= 3 and sp >= 2 and kept >= 80
        L.append(f"- H2 (cost): M2 is ≥ 3× smaller and ≥ 2× faster than M1 and keeps ≥ 80% of the FP32 "
                 f"personalization gain: {sz:.1f}× smaller, {sp:.1f}× faster, keeps {kept:.0f}% of the gain → "
                 f"**{'SUPPORTED' if ok else 'NOT SUPPORTED'}**.")
    else:
        L.append(f"- H2 (cost): gain kept after INT8 = {kept:.0f}% (size/speed need --mode bench).")

    # Table 3: ablations
    L += ["", "## Table 3: ablations (angular error °, mean ± std over seeds)", "",
          "### (a) Personalization × quantization on the M0 backbone (one factor at a time)", "",
          "| Exp. | Personalization | Precision | Error (°) |", "|---|---|---|---|",
          f"| E1 | none | FP32 | {fmt('m0_fp32', f'{best}_k0')} |",
          f"| E2 | k = {K} ({best}) | FP32 | {fmt('m0_fp32', f'{best}_k{K}')} |",
          f"| E3 | none | INT8 | {fmt('m0_int8', f'{best}_k0')} |",
          f"| E4 = M2 | k = {K} ({best}) | INT8 | {fmt('m0_int8', f'{best}_k{K}')} |", "",
          "### (b) Number of calibration images k (M2 backbone, INT8)", "",
          "| method | " + " | ".join(f"k = {k}" for k in KS) + " |", "|---|" + "---|" * len(KS)]
    for m in METHODS:
        L.append(f"| {m} | " + " | ".join(f"{_agg(V['m0_int8'], f'{m}_k{k}')[0]:.2f}" for k in KS) + " |")
    if V["m1_fp32"]:
        L += ["", "### (c) Does personalization also help the big reference? (ResNet-18 FP32)", "",
              "| method | " + " | ".join(f"k = {k}" for k in KS) + " |", "|---|" + "---|" * len(KS)]
        for m in METHODS:
            L.append(f"| {m} | " + " | ".join(f"{_agg(V['m1_fp32'], f'{m}_k{k}')[0]:.2f}" for k in KS) + " |")

    # per-person table (error analysis)
    L += ["", f"## Per-person error (°), mean over seeds: who benefits from personalization?", "",
          f"| person | M0 | M1 | M2 k=0 | M2 k={K} |", "|---|---|---|---|---|"]
    def pp(v, key, p):
        x = [r["results"][key]["test_err"] for r in V[v] if r["test_person"] == p]
        return f"{np.mean(x):.2f}" if x else "–"
    for p in PERSONS:
        L.append(f"| {p} | {pp('m0_fp32', f'{best}_k0', p)} | {pp('m1_fp32', f'{best}_k0', p)} | "
                 f"{pp('m0_int8', f'{best}_k0', p)} | {pp('m0_int8', f'{best}_k{K}', p)} |")
    open(os.path.join(out, "final_results.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))

    # machine-readable numbers for the report/poster/video (single source of truth)
    js = {v: {f"{m}_k{k}": _agg(V[v], f"{m}_k{k}")[:2] for m in METHODS for k in KS} for v in V if V[v]}
    json.dump(dict(best_method=best, k_main=K, errors_mean_std=js,
                   cost={f"{k[0]}_{k[1]}": v for k, v in costs.items()}),
              open(os.path.join(out, "final_numbers.json"), "w"), indent=1)

    # Fig: error vs k
    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    for v, lab, st in (("m0_int8", "M2 backbone (MNv3-S INT8)", "o-"), ("m0_fp32", "M0 backbone (MNv3-S FP32)", "s--"),
                       ("m1_fp32", "M1 (ResNet-18 FP32)", "^-")):
        if not V[v]: continue
        mu = [_agg(V[v], f"{best}_k{k}")[0] for k in KS]; sd = [_agg(V[v], f"{best}_k{k}")[1] for k in KS]
        ax.errorbar(KS, mu, yerr=sd, fmt=st, capsize=3, label=lab)
    ax.set(xlabel="calibration images k", ylabel="angular error (°)", title=f"Personalization ({best})")
    ax.set_xticks(KS); ax.grid(alpha=.3); ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig_error_vs_k.png"), dpi=200); plt.close()

    # Fig: accuracy vs latency
    if costs:
        fig, ax = plt.subplots(figsize=(4.6, 3.3))
        pts = [("M0", "m0_fp32", "m0", "fp32", f"{best}_k0"), ("M1", "m1_fp32", "m1", "fp32", f"{best}_k0"),
               (f"M1 + k={K}", "m1_fp32", "m1", "fp32", f"{best}_k{K}"),
               ("M2 (k=0)", "m0_int8", "m0", "int8", f"{best}_k0"), (f"M2 (k={K})", "m0_int8", "m0", "int8", f"{best}_k{K}")]
        for lab, v, key, prec, rk in pts:
            if not V[v] or (key, prec) not in costs: continue
            lat = costs[(key, prec)][3]; m_, s_ = _agg(V[v], rk)[:2]
            ax.errorbar(lat["median"], m_, yerr=s_, xerr=[[lat["median"] - lat["q1"]], [lat["q3"] - lat["median"]]],
                        fmt="o", capsize=3)
            ax.annotate(lab, (lat["median"], m_), textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax.set(xlabel="CPU latency per image (ms), lower is better", ylabel="angular error (°), lower is better",
               title="Accuracy vs latency")
        ax.grid(alpha=.3); plt.tight_layout(); plt.savefig(os.path.join(out, "fig_accuracy_vs_latency.png"), dpi=200)
        plt.close()

    # Fig: per-person, M0 vs M2
    fig, ax = plt.subplots(figsize=(7, 3))
    xs = np.arange(len(PERSONS)); w = .27
    for i, (v, key, lab) in enumerate((("m0_fp32", f"{best}_k0", "M0"), ("m1_fp32", f"{best}_k0", "M1"),
                                       ("m0_int8", f"{best}_k{K}", f"M2 (k={K})"))):
        if not V[v]: continue
        y = [np.mean([r["results"][key]["test_err"] for r in V[v] if r["test_person"] == p] or [np.nan]) for p in PERSONS]
        ax.bar(xs + (i - 1) * w, y, w, label=lab)
    ax.set_xticks(xs); ax.set_xticklabels(PERSONS, fontsize=7); ax.set_ylabel("angular error (°)")
    ax.legend(fontsize=7); ax.set_title("Error per unseen person"); plt.tight_layout()
    plt.savefig(os.path.join(out, "fig_per_person.png"), dpi=200); plt.close()
    print("wrote", out)


# ======================================================================= main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["export", "features", "calib", "bench", "summary", "qsweep", "qdiag"], required=True)
    ap.add_argument("--data"); ap.add_argument("--res", default="results")
    ap.add_argument("--models", nargs="*", default=["m0", "m1"])
    ap.add_argument("--variants", nargs="*", default=["m0_fp32", "m0_int8", "m1_fp32"])
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="*", default=list(range(15)))
    ap.add_argument("--size", type=int, default=112)
    ap.add_argument("--n-calib", type=int, default=512, help="training images used to calibrate INT8 ranges")
    ap.add_argument("--draws", type=int, default=20, help="random calibration draws per person and k")
    ap.add_argument("--k-main", type=int, default=9)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quant", default="minmax", choices=QUANT_RECIPES + ["auto"], help="INT8 recipe used by --mode export")
    ap.add_argument("--recipes", nargs="*", default=None, help="--mode qsweep: recipes to try (default all)")
    ap.add_argument("--random-weights", action="store_true", help="export without checkpoints (latency only)")
    ap.add_argument("--threads", type=int, nargs="*", default=[1, 4])
    ap.add_argument("--warmup", type=int, default=50); ap.add_argument("--runs", type=int, default=500)
    ap.add_argument("--bench-seed", type=int, default=0); ap.add_argument("--bench-fold", type=int, default=0)
    ap.add_argument("--tag", default="laptop"); ap.add_argument("--note", default="")
    ap.add_argument("--cost-tag", default="")
    a = ap.parse_args()

    if a.mode in ("export", "features", "qsweep", "qdiag"):
        from train_m0 import GazeData
        data = GazeData(a.data) if a.data else None
    if a.mode == "export":
        for key in a.models:
            for s in a.seeds:
                for f in a.folds:
                    export_one(key, s, f, a, data)
    elif a.mode == "features":
        for v in a.variants:
            for s in a.seeds:
                for f in a.folds:
                    features_one(v, s, f, a, data)
    elif a.mode == "calib":
        for v in a.variants:
            for s in a.seeds:
                for f in a.folds:
                    calib_one(v, s, f, a)
    elif a.mode == "qsweep":
        qsweep(a, data)
    elif a.mode == "qdiag":
        qdiag(a, data)
    elif a.mode == "bench":
        bench(a)
    else:
        summary(a)
