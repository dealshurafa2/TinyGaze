"""AICCONF revision, items 12 and 13: cross-day calibration and person-level tests.

Item 12 (cross-day calibration). In the paper the k calibration images and the test images of a
person are drawn from the same pool, so they can come from the same recording day (even
near-duplicate frames). Here the calibration images come from some recording days and the test
images from OTHER days of the same person. MPIIFaceGaze stores every image under pXX/dayYY/,
and results/data/lopo_splits.json keeps that path for every image in the same order as the
feature files, so no retraining and no new features are needed: this script only re-runs the
closed-form personalization on the saved features (CPU, a few minutes).

Protocols (k images for calibration, error measured on the test images):
  random      the paper's protocol (k random images, test on all other images). Sanity check:
              it must reproduce Table II (e.g. M2 about 5.44 deg at k = 9).
  cross_day   pick one recording day at random (a day with >= k + MIN_REST images), take k
              images of that day, test on ALL images of the person's OTHER days.
              = "calibrate in one session, use the system on other days".
  same_day    same calibration draws as cross_day, but test on the other images of the SAME day.
              (control: how much of the paper's gain comes from same-day images?)
  chrono      sort the person's days by their number; the earliest days that hold the first half
              of the person's images (the day boundary closest to 50%) form the calibration
              pool, the later days the test set.
              k random images from the early days, test on all images of the later days.
              = "calibrate on some days, test on later days".
For every protocol the error WITHOUT calibration (k = 0) is computed on exactly the same test
images, so the gain is measured on the same images. Lambda is chosen on the validation person of
the fold with the same protocol (nested, as in the paper). 20 draws per person, k and protocol.

Item 13 (person-level tests). --mode stats reads the per-fold JSONs that m1_m2.py --mode calib
already wrote (results/calib/<variant>/seed*/fold*.json; one fold = one test person), so the error
of every person for calibrated M0 and calibrated ResNet-18 is recovered without re-running
anything. It then runs the paper's test for every comparison (n = 15 people, errors averaged over
seeds, two-sided Wilcoxon signed-rank test, 95% percentile bootstrap over people, 20,000
resamples) and the same test for the cross-day results.

Usage (Colab, after mounting Drive; RES is the folder with features/ and calib/):
  python crossday.py --mode crossday --res "$RES" --data "$DATA"   # item 12, about 10-20 min on CPU
  python crossday.py --mode stats    --res "$RES"            # items 4, 12, 13 tables -> RES/aicconf/

Dataset: A. Bulling, MPIIFaceGaze, DaRUS, V1, 2023, doi:10.18419/DARUS-3240;
X. Zhang, Y. Sugano, M. Fritz, A. Bulling, "It's Written All Over Your Face: Full-Face
Appearance-Based Gaze Estimation", CVPR Workshops 2017.
"""
import argparse, glob, json, os, sys
from multiprocessing import Pool

import numpy as np

PERSONS = [f"p{i:02d}" for i in range(15)]
VARIANTS = ["m0_fp32", "m0_int8", "m1_fp32", "m1_int8"]
NAMES = {"m0_fp32": "M0 (MobileNetV3-Small FP32)", "m0_int8": "M2 (MobileNetV3-Small INT8 weights)",
         "m1_fp32": "M1 (ResNet-18 FP32)", "m1_int8": "M1-INT8 (ResNet-18 INT8)"}
SHORT = {"m0_fp32": "M0", "m0_int8": "M2", "m1_fp32": "M1", "m1_int8": "M1-INT8"}
PROTOCOLS = ["random", "cross_day", "same_day", "chrono"]
LAMBDAS = {"offset": [0.0, 0.5, 1, 2, 4, 8],                      # same grids as m1_m2.py
           "affine": [0.01, 0.1, 1, 10, 100, 1000],
           "head": [0.1, 1, 10, 100, 1000, 1e4, 1e5]}
MIN_REST = 10       # a calibration day must keep >= 10 other images for the same-day control
HERE = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------------------ helpers
def folds():
    """Same LOPO folds as make_splits_and_stats.lopo_folds: val = next person."""
    return [dict(fold=k, test=p, val=PERSONS[(k + 1) % 15]) for k, p in enumerate(PERSONS)]


def angular_error_deg(P, Y):
    """Same as gaze_utils.angular_error_deg, in numpy (pitch, yaw in radians)."""
    def vec(py):
        p, y = py[:, 0], py[:, 1]
        return np.stack([-np.cos(p) * np.sin(y), -np.sin(p), -np.cos(p) * np.cos(y)], 1)
    c = np.clip((vec(np.asarray(P, np.float64)) * vec(np.asarray(Y, np.float64))).sum(1), -1, 1)
    return np.rad2deg(np.arccos(c))


def load_days(splits_path):
    ids = json.load(open(splits_path))["sample_ids"]
    return {p: np.array([int(s.split("/")[1].replace("day", "")) for s in ids[p]]) for p in PERSONS}


def load_days_from_data(data_dir):
    """Day of every image and its gaze label, read from the prepared pXX.npz files (same order
    as the feature files, because m1_m2.py --mode features reads the same arrays)."""
    days, gaze = {}, {}
    for p in PERSONS:
        d = np.load(os.path.join(data_dir, f"{p}.npz"))
        days[p] = np.array([int(str(s).split("/")[1].replace("day", "")) for s in d["ids"]])
        gaze[p] = d["gaze"].astype(np.float32)
    return days, gaze


def find_splits(res, given):
    for c in [given, os.path.join(res, "data", "lopo_splits.json"),
              os.path.join(HERE, "..", "results", "data", "lopo_splits.json"),
              os.path.join(HERE, "lopo_splits.json")]:
        if c and os.path.exists(c):
            return c
    sys.exit("lopo_splits.json not found: pass --splits (it is in the GitHub repo under results/data/)")


# ------------------------------------------------------------------------------ draws
def make_draws(protocol, days, k, n_draws, rng):
    """List of (calibration indices, test indices) for one person."""
    n = len(days)
    idx_all = np.arange(n)
    out = []
    if protocol == "random":
        for _ in range(n_draws):
            c = rng.choice(n, k, replace=False)
            out.append((c, np.setdiff1d(idx_all, c)))
        return out
    if protocol in ("cross_day", "same_day"):
        u, cnt = np.unique(days, return_counts=True)
        ok = u[cnt >= k + MIN_REST]
        for _ in range(n_draws):
            d = rng.choice(ok)
            pool = idx_all[days == d]
            c = rng.choice(pool, k, replace=False)
            t = idx_all[days != d] if protocol == "cross_day" else np.setdiff1d(pool, c)
            out.append((c, t))
        return out
    if protocol == "chrono":
        u, cnt = np.unique(days, return_counts=True)           # unique days, sorted by number
        cs = np.cumsum(cnt)[:-1]                                 # images up to each possible cut
        ok = np.where(cs >= k)[0]
        cut = u[ok[np.argmin(np.abs(cs[ok] - n / 2.0))]]         # day boundary closest to half
        early, late = idx_all[days <= cut], idx_all[days > cut]
        for _ in range(n_draws):
            out.append((rng.choice(early, k, replace=False), late))
        return out
    raise ValueError(protocol)


# ------------------------------------------------------------------------------ fitting
def errors_for_lambdas(method, lams, F, B, Y, draws, lam_b=None):
    """Mean error over draws for every lambda (same draws for all lambdas), plus the
    uncalibrated error on the same test images. Same estimator as m1_m2.fit_predict."""
    E = np.zeros(len(lams)); base = 0.0
    for c, t in draws:
        k = len(c)
        Bc, Yc, Bq, Yq = B[c], Y[c], B[t], Y[t]
        base += angular_error_deg(Bq, Yq).mean()
        R = Yc - Bc
        if method == "offset":
            for i, lam in enumerate(lams):
                E[i] += angular_error_deg(Bq + R.sum(0) / (k + lam), Yq).mean()
            continue
        off = R.sum(0) / (k + (lam_b or 0.0))
        Rc = R - R.mean(0)
        if method == "affine":
            mu_b = Bc.mean(0); Bcc = Bc - mu_b
            for i, lam in enumerate(lams):
                D = np.linalg.solve(Bcc.T @ Bcc + lam * np.eye(2), Bcc.T @ Rc)
                E[i] += angular_error_deg(Bq + (Bq - mu_b) @ D + off, Yq).mean()
            continue
        Fc = F[c]; mu_f = Fc.mean(0); Fcc = Fc - mu_f       # head (kernel ridge on the features)
        K = Fcc @ Fcc.T
        G = (F[t] - mu_f) @ Fcc.T                            # (n_test, k), shared by all lambdas
        for i, lam in enumerate(lams):
            alpha = np.linalg.solve(K + lam * np.eye(k), Rc)
            E[i] += angular_error_deg(Bq + G @ alpha + off, Yq).mean()
    return E / len(draws), base / len(draws)


def crossday_one(job):
    variant, seed, fold, a, days, gaze = job
    out_dir = os.path.join(a.res, "crossday", variant, f"seed{seed}")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"fold{fold:02d}.json")
    if os.path.exists(path) and not a.force:
        return path
    fpath = os.path.join(a.res, "features", variant, f"seed{seed}", f"fold{fold:02d}.npz")
    if not os.path.exists(fpath):
        print("missing", fpath, "(run m1_m2.py --mode features first)", flush=True)
        return None
    d = np.load(fpath)
    f = folds()[fold]
    roles = {}
    for role, person in (("val", f["val"]), ("test", f["test"])):
        F, B, Y = (d[f"{role}_F"].astype(np.float64), d[f"{role}_base"].astype(np.float64),
                   d[f"{role}_Y"].astype(np.float64))
        assert len(Y) == len(days[person]), (f"{variant} seed {seed} fold {fold}: {role} has {len(Y)} rows, "
                                             f"lopo_splits.json has {len(days[person])} ids for {person}")
        if gaze is not None:   # the labels must be the person's labels in the same order
            assert np.allclose(Y, gaze[person], atol=1e-5), f"{variant} fold {fold}: {role} labels do not match {person}.npz"
        roles[role] = (F, B, Y, days[person])
    res = dict(variant=variant, seed=seed, fold=fold, test_person=f["test"], val_person=f["val"],
               draws=a.draws, min_rest=MIN_REST, results={})
    for pi, protocol in enumerate(PROTOCOLS):
        for k in a.ks:
            lam_off = None
            for method in a.methods:                         # offset first: its lambda -> lam_b
                rng_v = np.random.default_rng([seed, fold, k, pi, 0])
                rng_t = np.random.default_rng([seed, fold, k, pi, 1])
                Fv, Bv, Yv, Dv = roles["val"]
                Ft, Bt, Yt, Dt = roles["test"]
                dv = make_draws(protocol, Dv, k, a.draws, rng_v)
                dt = make_draws(protocol, Dt, k, a.draws, rng_t)
                lams = LAMBDAS[method]
                Ev, _ = errors_for_lambdas(method, lams, Fv, Bv, Yv, dv, lam_off)
                lam = lams[int(np.argmin(Ev))]
                if method == "offset": lam_off = lam
                Et, base = errors_for_lambdas(method, [lam], Ft, Bt, Yt, dt, lam_off)
                res["results"][f"{protocol}_{method}_k{k}"] = dict(
                    test_err=float(Et[0]), base_err=float(base), lam=lam, lam_offset=lam_off,
                    val_err=float(Ev.min()), n_test=float(np.mean([len(t) for _, t in dt])))
    json.dump(res, open(path, "w"), indent=1)
    r = res["results"]; m = "head" if "head" in a.methods else a.methods[-1]; k = 9 if 9 in a.ks else a.ks[0]
    print(f"crossday {variant} seed {seed} fold {fold} ({f['test']}), {m} k={k}: " + " | ".join(
        f"{p} {r[f'{p}_{m}_k{k}']['base_err']:.2f}->{r[f'{p}_{m}_k{k}']['test_err']:.2f}" for p in PROTOCOLS),
        flush=True)
    return path


# ------------------------------------------------------------------------------ statistics
def paired(x, y, n_boot=20000, seed=0):
    """x, y: per-person errors (15). Negative mean = x better. Wilcoxon two-sided + bootstrap."""
    from scipy.stats import wilcoxon
    x, y = np.asarray(x), np.asarray(y); dlt = x - y
    rng = np.random.default_rng(seed)
    bs = dlt[rng.integers(0, len(dlt), (n_boot, len(dlt)))].mean(1)
    p = float(wilcoxon(x, y).pvalue) if np.any(dlt != 0) else 1.0
    return dict(mean=float(dlt.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                wins=int((dlt < 0).sum()), n=int(len(dlt)), p=p)


def rel_reduction(x_after, y_before, n_boot=20000, seed=0):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x_after), np.asarray(y_before)
    idx = rng.integers(0, len(x), (n_boot, len(x)))
    r = 1 - x[idx].mean(1) / y[idx].mean(1)
    return dict(rel=float(1 - x.mean() / y.mean()), ci=[float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))])


def per_person(files, key, field="test_err"):
    """{person: mean over seeds} from per-fold JSONs; also the per-seed 15-person means."""
    by_p, by_s = {}, {}
    for fn in files:
        r = json.load(open(fn))
        if key not in r["results"]: continue
        v = r["results"][key][field]
        by_p.setdefault(r["test_person"], []).append(v)
        by_s.setdefault(r["seed"], {})[r["test_person"]] = v
    seeds_full = [s for s, d in by_s.items() if len(d) == 15]
    seed_means = [np.mean(list(by_s[s].values())) for s in sorted(seeds_full)]
    return {p: float(np.mean(v)) for p, v in by_p.items()}, seed_means


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


def stats(a):
    out = os.path.join(a.res, "aicconf"); os.makedirs(out, exist_ok=True)
    md, tex, J = [], [], {}
    ms = lambda v: f"{np.mean(v):.2f} ± {np.std(v):.2f}" if len(v) else "n/a"
    m = a.method

    # ---------- item 13 (+ item 4): per-person errors from the existing calib JSONs
    calib = {v: sorted(glob.glob(os.path.join(a.res, "calib", v, "seed*", "fold*.json"))) for v in VARIANTS}
    P, S = {}, {}
    for v in VARIANTS:
        if not calib[v]: continue
        for k in (0, a.k):
            P[(v, k)], S[(v, k)] = per_person(calib[v], f"{m}_k{k}")
    if P:
        md += [f"# AICCONF new results (method: {m}, k = {a.k})", "",
               "## Item 13: error of each unseen person (degrees, mean over seeds, same-session calibration as in the paper)", "",
               "| person | " + " | ".join(f"{SHORT[v]} k={k}" for (v, k) in P) + " |",
               "|---|" + "---|" * len(P)]
        for p in PERSONS:
            md.append(f"| {p} | " + " | ".join(f"{P[c].get(p, float('nan')):.2f}" for c in P) + " |")
        md.append("| **mean** | " + " | ".join(f"**{np.mean(list(P[c].values())):.2f}**" for c in P) + " |")
        md.append("| mean ± std over seeds | " + " | ".join(ms(S[c]) for c in P) + " |")
        J["per_person"] = {f"{v}_k{k}": P[(v, k)] for (v, k) in P}
        J["seed_means"] = {f"{v}_k{k}": S[(v, k)] for (v, k) in S}
        comps = [(("m0_int8", a.k), ("m0_fp32", 0)), (("m0_int8", a.k), ("m0_int8", 0)),
                 (("m0_int8", 0), ("m0_fp32", 0)), (("m0_int8", a.k), ("m1_fp32", 0)),
                 (("m0_int8", a.k), ("m0_fp32", a.k)), (("m0_int8", a.k), ("m1_fp32", a.k)),
                 (("m0_fp32", a.k), ("m0_fp32", 0)), (("m1_fp32", a.k), ("m1_fp32", 0)),
                 (("m0_int8", a.k), ("m1_int8", a.k)), (("m1_int8", a.k), ("m1_fp32", a.k))]
        md += ["", "## Items 4 and 13: paired tests over the 15 people (negative = first model better)", "",
               "Two-sided Wilcoxon signed-rank test, n = 15 people (errors averaged over seeds), "
               "95% percentile bootstrap over people (20,000 resamples, seed 0). Exploratory, not corrected.", "",
               "| comparison | mean diff (°) | 95% CI | wins | p |", "|---|---|---|---|---|"]
        J["tests_same_session"] = {}
        for x, y in comps:
            if x not in P or y not in P or len(P[x]) < 15 or len(P[y]) < 15: continue
            t = paired([P[x][p] for p in PERSONS], [P[y][p] for p in PERSONS])
            name = f"{SHORT[x[0]]} (k={x[1]}) vs. {SHORT[y[0]]} (k={y[1]})"
            J["tests_same_session"][name] = t
            md.append(f"| {name} | {t['mean']:+.2f} | [{t['ci'][0]:.2f}, {t['ci'][1]:.2f}] | "
                      f"{t['wins']}/15 | {fmt_p(t['p'])} |")
            tname = name.replace("k=", "$k$=").replace("vs.", "vs.\\")
            tex.append(f"{tname} & ${t['mean']:+.2f}$ & "
                       f"$[{t['ci'][0]:.2f},{t['ci'][1]:.2f}]$ & {t['wins']}/15 & "
                       f"{fmt_p(t['p']).replace('<', '$<$')}\\\\")
        if ("m0_int8", a.k) in P and ("m0_fp32", 0) in P:
            x = [P[("m0_int8", a.k)][p] for p in PERSONS]; y = [P[("m0_fp32", 0)][p] for p in PERSONS]
            h1 = rel_reduction(x, y)
            keep = [i for i, p in enumerate(PERSONS) if p != "p03"]
            h1_wo = 1 - np.mean([x[i] for i in keep]) / np.mean([y[i] for i in keep])
            J["H1"] = dict(**h1, rel_without_p03=float(h1_wo))
            md += ["", f"H1 check: relative reduction M2 (k={a.k}) vs. M0 (k=0) = {100 * h1['rel']:.1f}% "
                       f"(95% bootstrap CI {100 * h1['ci'][0]:.0f}–{100 * h1['ci'][1]:.0f}%), "
                       f"without p03 {100 * h1_wo:.1f}%."]

    # ---------- item 7: which INT8 recipe each exported backbone used
    rec = {}
    for key in ("m0", "m1"):
        fs = sorted(glob.glob(os.path.join(a.res, "onnx", key, "seed*", "fold*_int8_recipe.txt")))
        rec[key] = sorted({open(f).read().strip() for f in fs})
        if not fs:   # recipe files are written by the newer export; older exports used the default
            rec[key] = ["no recipe file (exported with the default recipe 'minmax' = W8A8 static)"]
    J["int8_recipes"] = rec
    md += ["", "## Item 7: INT8 recipe of the exported backbones (read from results/onnx/*/seed*/fold*_int8_recipe.txt)", "",
           f"- M0/M2 backbone: {', '.join(rec['m0'])}",
           f"- ResNet-18 INT8: {', '.join(rec['m1'])}  (minmax = per-channel INT8 weights + UINT8 activations, "
           "static post-training quantization, MinMax ranges from 512 training images; w8a32 = weights only)"]

    # ---------- item 12: cross-day calibration
    cd = {v: sorted(glob.glob(os.path.join(a.res, "crossday", v, "seed*", "fold*.json"))) for v in VARIANTS}
    if any(cd.values()):
        md += ["", f"## Item 12: calibration on some days, test on other days ({m}, k = {a.k}; "
                   "mean ± std over seeds of the 15-person mean)", "",
               "Base = the same model without calibration, measured on exactly the same test images.", "",
               "| model | protocol | test images / person | base (°) | calibrated (°) | gain (°) | gain (%) | people improved |",
               "|---|---|---|---|---|---|---|---|"]
        J["crossday"] = {}
        CDP = {}
        for v in VARIANTS:
            if not cd[v]: continue
            for proto in PROTOCOLS:
                key = f"{proto}_{m}_k{a.k}"
                pc, sc = per_person(cd[v], key, "test_err")
                pb, sb = per_person(cd[v], key, "base_err")
                pn, _ = per_person(cd[v], key, "n_test")
                if len(pc) < 15: continue
                CDP[(v, proto)] = (pc, pb)
                c = [pc[p] for p in PERSONS]; b = [pb[p] for p in PERSONS]
                t = paired(c, b)
                gain = np.mean(b) - np.mean(c)
                J["crossday"][f"{v}_{proto}"] = dict(per_person_cal=pc, per_person_base=pb, seed_means_cal=sc,
                                                     seed_means_base=sb, test_vs_base=t,
                                                     n_test_mean=float(np.mean(list(pn.values()))))
                md.append(f"| {SHORT[v]} | {proto} | {np.mean(list(pn.values())):.0f} | {ms(sb)} | {ms(sc)} | "
                          f"{gain:.2f} | {100 * gain / np.mean(b):.1f}% | {t['wins']}/15 (p {fmt_p(t['p'])}) |")
        md += ["", "### Paired tests for the cross-day protocol (n = 15 people)", "",
               "| comparison | mean diff (°) | 95% CI | wins | p |", "|---|---|---|---|---|"]
        J["tests_crossday"] = {}
        tex.append("% ---- cross-day")
        cmp_cd = []
        for proto in ("cross_day", "chrono"):
            cmp_cd += [((("m0_int8", proto, "cal"), ("m0_int8", proto, "base"))),
                       ((("m0_int8", proto, "cal"), ("m0_fp32", proto, "base"))),
                       ((("m0_int8", proto, "cal"), ("m0_fp32", proto, "cal"))),
                       ((("m0_int8", proto, "cal"), ("m1_fp32", proto, "base"))),
                       ((("m0_int8", proto, "cal"), ("m1_fp32", proto, "cal")))]
        cmp_cd += [((("m0_int8", "cross_day", "cal"), ("m0_int8", "same_day", "cal")))]

        def get(v, proto, which):
            if (v, proto) not in CDP: return None
            d = CDP[(v, proto)][0 if which == "cal" else 1]
            return [d[p] for p in PERSONS]
        for x, y in cmp_cd:
            xv, yv = get(*x), get(*y)
            if xv is None or yv is None: continue
            t = paired(xv, yv)
            lab = lambda z: f"{SHORT[z[0]]} {'k=' + str(a.k) if z[2] == 'cal' else 'k=0'} [{z[1]}]"
            name = f"{lab(x)} vs. {lab(y)}"
            J["tests_crossday"][name] = t
            md.append(f"| {name} | {t['mean']:+.2f} | [{t['ci'][0]:.2f}, {t['ci'][1]:.2f}] | {t['wins']}/15 | {fmt_p(t['p'])} |")
            tex.append(f"{name} & ${t['mean']:+.2f}$ & $[{t['ci'][0]:.2f},{t['ci'][1]:.2f}]$ & {t['wins']}/15 & "
                       f"{fmt_p(t['p']).replace('<', '$<$')}\\\\")
        if ("m0_int8", "cross_day") in CDP:
            pc, pb = CDP[("m0_int8", "cross_day")]
            md += ["", "### M2 per person, cross-day (°)", "", "| person | base | calibrated | change |", "|---|---|---|---|"]
            for p in PERSONS:
                md.append(f"| {p} | {pb[p]:.2f} | {pc[p]:.2f} | {pc[p] - pb[p]:+.2f} |")
    open(os.path.join(out, "aicconf_new_results.md"), "w").write("\n".join(md) + "\n")
    open(os.path.join(out, "aicconf_table_rows.tex"), "w").write("\n".join(tex) + "\n")
    json.dump(J, open(os.path.join(out, "aicconf_new_results.json"), "w"), indent=1)
    print("\n".join(md))
    print("\nwrote", out)


# ------------------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["crossday", "stats"], required=True)
    ap.add_argument("--res", default="results", help="folder with features/ and calib/ (Drive: CS4085/results)")
    ap.add_argument("--splits", default=None, help="lopo_splits.json (default: found automatically)")
    ap.add_argument("--data", default=None, help="folder with p00.npz ... p14.npz: day labels are read from the "
                                                 "image ids there and the labels are checked against the features")
    ap.add_argument("--variants", nargs="*", default=VARIANTS)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--folds", type=int, nargs="*", default=list(range(15)))
    ap.add_argument("--ks", type=int, nargs="*", default=[9], help="crossday: k values (paper main k = 9)")
    ap.add_argument("--methods", nargs="*", default=["offset", "head"], help="crossday: offset must come first")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--method", default="head", help="stats: personalization method to report (M2 uses head)")
    ap.add_argument("--k", type=int, default=9, help="stats: k to report")
    a = ap.parse_args()
    if a.mode == "crossday":
        if a.data:
            days, gaze = load_days_from_data(a.data)
            print("day labels and alignment check from", a.data)
        else:
            days, gaze = load_days(find_splits(a.res, a.splits)), None
        jobs = [(v, s, f, a, days, gaze) for v in a.variants for s in a.seeds for f in a.folds]
        with Pool(max(1, a.workers)) as pool:
            done = [p for p in pool.imap_unordered(crossday_one, jobs) if p]
        print(f"{len(done)}/{len(jobs)} fold files in {os.path.join(a.res, 'crossday')}")
    else:
        stats(a)
