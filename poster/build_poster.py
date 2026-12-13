"""Fill the official course poster template (CS4085_Research_Poster_Template_A1.pptx, A1 portrait)
with TinyGaze content. Keeps every template shape, colour and font; only text and figures change.

Usage:
    python build_poster.py [template.pptx] [report_figures_dir] [out_dir]
Defaults assume the project folder layout (template in the project root, figures in ../report/figures).

Numbers come from poster_results.json. Any null prints as a red [TBD] so you can see what is missing.
When item3-experiments/final/final_numbers.json is ready, copy its values into poster_results.json,
re-run, then export: PowerPoint File > Export > PDF, or
    soffice --headless --convert-to pdf TinyGaze_Final_Poster.pptx
and rename the PDF to 2_Poster.pdf. Needs python-pptx, qrcode, pillow, matplotlib.
"""
import copy, json, os, sys
import qrcode
from PIL import Image
from pptx import Presentation
from pptx.util import Mm, Emu
from pptx.dml.color import RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
TPL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "CS4085_Research_Poster_Template_A1.pptx")
FIG = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "report", "figures")
OUT = sys.argv[3] if len(sys.argv) > 3 else HERE
R = json.load(open(os.path.join(HERE, "poster_results.json")))
GITHUB = "https://github.com/dealshurafa2/tinygaze"
TBD_RED = RGBColor(0xE0, 0x00, 0x00)
GEN = os.path.join(OUT, "_gen"); os.makedirs(GEN, exist_ok=True)

prs = Presentation(TPL)
slide = prs.slides[0]
SH = {s.name: s for s in slide.shapes}
def shp(name): return SH[name]

# --------------------------------------------------------------------------- helpers
def v(x, fmt="{}", label="TBD"):
    """(text, is_tbd)"""
    return ("[" + label + "]", True) if x is None else (fmt.format(x), False)

def fill(name, paras):
    """Rewrite a text box, keeping the template formatting.
    paras: list of paragraphs; each paragraph: list of runs (text, (p, r)) or (text, (p, r), is_tbd)
    where (p, r) = index of the template paragraph/run whose formatting the new run copies."""
    tf = shp(name).text_frame
    txBody = tf._txBody
    tpl_p = [copy.deepcopy(p._p) for p in tf.paragraphs]
    tpl_r = {(pi, ri): copy.deepcopy(r._r) for pi, p in enumerate(tf.paragraphs) for ri, r in enumerate(p.runs)}
    for p in list(txBody.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}p")):
        txBody.remove(p)
    for para in paras:
        first_ref = para[0][1]
        p_el = copy.deepcopy(tpl_p[first_ref[0]])
        for child in list(p_el):
            if child.tag.endswith("}r") or child.tag.endswith("}br") or child.tag.endswith("}fld"):
                p_el.remove(child)
        end = p_el.find("{http://schemas.openxmlformats.org/drawingml/2006/main}endParaRPr")
        for run in para:
            text, ref = run[0], run[1]
            tbd = len(run) > 2 and run[2]
            r_el = copy.deepcopy(tpl_r[ref])
            r_el.find("{http://schemas.openxmlformats.org/drawingml/2006/main}t").text = text
            if end is not None: end.addprevious(r_el)
            else: p_el.append(r_el)
        txBody.append(p_el)
        if tbd_any(para):
            for r, run in zip(p_el.findall("{http://schemas.openxmlformats.org/drawingml/2006/main}r"), para):
                if len(run) > 2 and run[2]:
                    from pptx.text.text import _Run
                    rr = _Run(r, None); rr.font.color.rgb = TBD_RED; rr.font.bold = True

def tbd_any(para): return any(len(r) > 2 and r[2] for r in para)

def remove(name):
    el = shp(name)._element; el.getparent().remove(el)

def put_picture(path, box_name, pad_mm=1.5, remove_names=(), keep_box=False):
    """Place an image inside the bbox of a template shape, centred, aspect kept."""
    b = shp(box_name)
    x, y, w, h = Emu(b.left).mm + pad_mm, Emu(b.top).mm + pad_mm, Emu(b.width).mm - 2 * pad_mm, Emu(b.height).mm - 2 * pad_mm
    iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih); pw, ph = iw * sc, ih * sc
    pic = slide.shapes.add_picture(path, Mm(x + (w - pw) / 2), Mm(y + (h - ph) / 2), Mm(pw), Mm(ph))
    for n in remove_names: remove(n)
    if not keep_box: remove(box_name)
    return pic

def stack(paths, out, gap=12, width=1400):
    ims = [Image.open(p).convert("RGB") for p in paths]
    ims = [im.resize((width, round(im.height * width / im.width))) for im in ims]
    c = Image.new("RGB", (width, sum(i.height for i in ims) + gap * (len(ims) - 1)), "white")
    y = 0
    for im in ims: c.paste(im, (0, y)); y += im.height + gap
    c.save(out); return out

def qr(url, path):
    q = qrcode.QRCode(border=1, box_size=20, error_correction=qrcode.constants.ERROR_CORRECT_M)
    q.add_data(url); q.make(fit=True); q.make_image(fill_color="black", back_color="white").save(path)
    return path

m0, m1, m2, ab = R["m0"], R["m1"], R["m2"], R["ablation"]
def pct_drop(a, b): return None if a is None or b is None else round(100 * (a - b) / a)
def ratio(a, b): return None if a is None or b is None else round(a / b, 1)

# --------------------------------------------------------------------------- header
put_picture(os.path.join(HERE, "tinygaze_logo.png"), "Shape 3", pad_mm=2, remove_names=["Text 4"], keep_box=True)
fill("Poster title", [[("TinyGaze: ", (0, 0)), ("Personalized Eye-Gaze Tracking on Any Laptop Webcam", (0, 1))]])
fill("Text 7", [[("Danya Alshurafa (S23108143) · Sedra Masalha (S23108204)", (0, 0))]])
fill("Text 8", [[("Supervised by ", (0, 0)), ("Dr Naila Marir", (0, 1)),
                 (" · Effat College of Engineering · dealshurafa@effat.edu.sa · smmasalha@effat.edu.sa", (0, 2))]])
put_picture(qr(GITHUB, os.path.join(GEN, "qr_github.png")), "Shape 9", pad_mm=1, remove_names=["Text 10"], keep_box=True)
if R.get("video_url"):
    put_picture(qr(R["video_url"], os.path.join(GEN, "qr_video.png")), "Shape 12", pad_mm=1, remove_names=["Text 13"], keep_box=True)
else:
    fill("Text 13", [[("[TBD: video QR]", (0, 0), True)]])

# --------------------------------------------------------------------------- Introduction
fill("Text 17", [
    [("Gaze control needs ", (0, 0)),
     ("costly eye trackers", (0, 1)), ("; every laptop has a webcam.", (0, 2))],
    [("Gap: ", (1, 0)),
     ("personalization + INT8 never tested together", (1, 1)), (".", (1, 2))]])
fig1 = stack([os.path.join(FIG, "normalization_examples.png"), os.path.join(FIG, "m0_per_person.png")],
             os.path.join(GEN, "fig1_problem.png"))
put_picture(fig1, "Shape 18", remove_names=["Text 19"])
fill("Text 20", [[("Fig. 1 · Faces differ (top), so M0 errs 4° for some people, 11° for others.", (0, 0))]])
fill("Text 22", [[("Research question: ", (0, 0)),
                  ("Can a tiny INT8 gaze model, calibrated from 9 looks, cut error on new people by ≥15% at a fraction of a big model's cost?", (0, 1))]])

# --------------------------------------------------------------------------- Methodology
fill("Text 27", [[("MPIIFaceGaze", (0, 0))]])
fill("Text 30", [[("normalize face", (0, 0))]])
fill("Text 33", [[("M0 · M1 · M2", (0, 0))]])
fill("Text 36", [[("° · MB · ms", (0, 0))]])
fill("Text 39", [[("live in browser", (0, 0))]])
fill("Text 42", [[("M0 · Baseline", (0, 0))], [("MobileNetV3-S · 1.52 M", (1, 0))]])
fill("Text 44", [[("M1 · Reference", (0, 0))], [("ResNet-18 · 11.18 M", (1, 0))]])
fill("Text 46", [[("M2 · Ours", (0, 0))], [("INT8 + personal head", (1, 0))]])
put_picture(os.path.join(HERE, "m2_architecture_poster.png"), "Shape 47", remove_names=["Text 48"])
fill("Text 49", [[("Fig. 2 · M2: backbone with INT8 weights + tiny FP32 head calibrated per user.", (0, 0))]])
fill("Text 50", [[("Data: 37,667 images, 15 people, leave-one-person-out · Training: AdamW, lr 1e-3, 10 epochs · Hardware: Colab T4 GPU, CPU latency · mean ± std over 3 seeds", (0, 0))]])

# --------------------------------------------------------------------------- Results
e2 = v(m2["err"], "{:.2f}°"); e1 = v(m1["err"], "{:.2f}°")
d2 = v(pct_drop(m0["err"], m2["err"]), "−{}%")
l2 = v(m2["latency_ms"], "{:.2f} ms"); l1 = v(m1["latency_ms"], "{:.2f} ms")
fill("Text 53", [
    [("Main result: ", (0, 0)), ("M2 reaches ", (0, 1)), (e2[0], (0, 1), e2[1]), (" error, ", (0, 1)), (d2[0], (0, 1), d2[1]),
     (" vs M0 (", (0, 1)), (f"{m0['err']:.2f}°", (0, 1)), ("); M1 reaches ", (0, 1)), (e1[0], (0, 1), e1[1]), (".", (0, 1))],
    [("Cost: ", (1, 0)), (f"M2 {m2['size_mb']:.2f} MB, ", (1, 1)), (l2[0], (1, 1), l2[1]), (f"  vs  M1 {m1['size_mb']:.1f} MB, ", (1, 1)), (l1[0], (1, 1), l1[1]), (".", (1, 1))]])
fill("Text 56", [[("Error (°), lower = better", (0, 0))]])
# bars: length proportional to error on a 0-12° scale (mean predictor = 11.31°)
track_w = Emu(shp("Shape 59").width)
for key, lab, bar in [("m0", "Text 58", "Shape 60"), ("m1", "Text 62", "Shape 64"), ("m2", "Text 66", "Shape 68")]:
    val = R[key]["err"]; t = v(val, "{:.2f}")
    fill(lab, [[(t[0], (0, 0), t[1])]])
    if val is None: remove(bar)
    else: shp(bar).width = Emu(int(track_w * min(val, 12) / 12))
fill("Text 69", [[("Unseen people, 15 folds, 3 seeds. M2 with k = 9 looks. Mean predictor: 11.31°.", (0, 0))]])
h1 = v(R.get("h1_verdict"), "{}", "Supported / Not"); h2 = v(R.get("h2_verdict"), "{}", "Supported / Not")
fill("Text 75", [[("M2 ≥15% below M0", (0, 0))], [(h1[0], (1, 0), h1[1])]])
fill("Text 78", [[("≥3× smaller, 2× faster", (0, 0))], [(h2[0], (1, 0), h2[1])]])
a0 = v(None if ab["k0"] is None or m2["err"] is None else round(ab["k0"] - m2["err"], 2), "+{:.2f}°")
gk = v(ab["gain_kept_pct"], "{}%")
fill("Text 80", [[("Ablation: ", (0, 0)), ("no calibration (k=0) ", (0, 1)), (a0[0], (0, 1), a0[1]),
                  ("; INT8 keeps ", (0, 1)), (gk[0], (0, 1), gk[1]), (" of the gain", (0, 1))]])
fill("Text 84", [[(f"{m0['err']:.2f}", (0, 0)), (" → ", (0, 1)), (v(m2["err"], "{:.2f}", "?")[0], (0, 2), m2["err"] is None)]])
fill("Text 85", [[("mean angular error (°) from M0 to M2", (0, 0))]])
fill("Text 87", [[("1.52M", (0, 0))], [("params", (1, 0))]])
fill("Text 89", [[(v(m2["latency_ms"], "{:.2f} ms", "? ms")[0], (0, 0), m2["latency_ms"] is None)], [("CPU latency", (1, 0))]])
evk = R.get("fig_error_vs_k")
if evk and os.path.exists(evk):
    side = [evk] + ([R["fig_acc_latency"]] if R.get("fig_acc_latency") else [])
    ims = [Image.open(q).convert("RGB") for q in side]
    hh = min(i.height for i in ims); ims = [i.resize((round(i.width * hh / i.height), hh)) for i in ims]
    comb = Image.new("RGB", (sum(i.width for i in ims) + 30 * (len(ims) - 1), hh), "white"); xx = 0
    for i in ims: comb.paste(i, (xx, 0)); xx += i.width + 30
    comb.save(os.path.join(GEN, "fig4.png"))
    put_picture(os.path.join(GEN, "fig4.png"), "Shape 90", remove_names=["Text 91"])
    fill("Text 92", [[("Fig. 4 · Left: error vs calibration looks k. Right: error vs CPU latency per image.", (0, 0))]])
else:
    put_picture(os.path.join(FIG, "m0_loss_curves.png"), "Shape 90", remove_names=["Text 91"])
    fill("Text 92", [[("Fig. 4 · Training curves of M0 (15 folds, 3 seeds). ", (0, 0)),
                      ("[TBD: replace with fig_error_vs_k.png of M2]", (0, 0), True)]])

# --------------------------------------------------------------------------- Innovation
sx = round(m1["size_mb"] / m2["size_mb"], 1); lx = v(ratio(m1["latency_ms"], m2["latency_ms"]), "{}×")
fill("Text 96", [[("Tiny personal model", (0, 0))], [("INT8-weight backbone + head fitted to each user from 9 looks", (1, 0))]])
fill("Text 98", [[("Clean pipeline", (0, 0))], [("Own normalization; leakage-free leave-one-person-out; 3 seeds", (1, 0))]])
fill("Text 100", [[("Efficiency", (0, 0))], [(f"{sx}× smaller and ", (1, 0)), (lx[0], (1, 0), lx[1]), (" faster than ResNet-18 on CPU", (1, 0))]])
fill("Text 102", [[("Privacy & usability", (0, 0))], [("Runs on the laptop; no video leaves it; calibration in seconds", (1, 0))]])
put_picture(os.path.join(FIG, "demo_combined.png"), "Shape 103", remove_names=["Text 104"])
fill("Text 105", [[("Fig. 3 · Live in the browser: gaze before (orange) vs after calibration (cyan), and the Talk board.", (0, 0))]])

# --------------------------------------------------------------------------- Conclusion
fill("Text 108", [[("Main message: ", (0, 0)), ("a tiny INT8 model calibrated to its user reaches ", (0, 1)),
                   (e2[0], (0, 1), e2[1]), (".", (0, 1))]])
fill("Text 110", [[("H1 · ", (0, 0)), (h1[0], (0, 0), h1[1])], [("Calibration cuts M0's error by ", (1, 0)), (d2[0], (1, 0), d2[1])]])
fill("Text 112", [[("H2 · ", (0, 0)), (h2[0], (0, 0), h2[1])], [(f"{sx}× smaller, ", (1, 0)), (lx[0], (1, 0), lx[1]), (" faster than M1; keeps ", (1, 0)), (gk[0], (1, 0), gk[1]), (" of gain", (1, 0))]])
fill("Text 114", [[("Key strength", (0, 0))], [("Hardest people gain most: p03 11.1°→7.1°, p14 9.5°→6.0°", (1, 0))]])
fill("Text 116", [[("Limitation", (0, 0))], [("8-bit activations break it (11.6°); calibrated M1 still best (3.94°)", (1, 0))]])
fill("Text 118", [[("CORE TAKEAWAY", (0, 0))], [("A tiny model that knows its user can rival a big model that doesn't.", (1, 0))]])

# --------------------------------------------------------------------------- Future work & references
fill("Text 122", [[("Test on new people", (0, 0))], [("Fresh-session calibration with volunteers and larger datasets", (1, 0))]])
fill("Text 124", [[("Test with real users", (0, 0))], [("Our browser demo works; next, a study with people who cannot use a mouse", (1, 0))]])
fill("Text 127", [
    [("[1] Bulling, A. (2023). MPIIFaceGaze. DaRUS, V1. doi:10.18419/DARUS-3240.", (0, 0))],
    [("[2] Zhang, X., Sugano, Y., Fritz, M., Bulling, A. (2017). It's Written All Over Your Face: Full-Face Appearance-Based Gaze Estimation. CVPRW.", (1, 0))],
    [("[3] Howard, A. et al. (2019). Searching for MobileNetV3. ICCV.", (2, 0))]])

# --------------------------------------------------------------------------- footer
fill("Text 129", [[("CS 4085 Final Project · video: youtu.be/VwdZS-5bbnE", (0, 0))]])

out = os.path.join(OUT, "TinyGaze_Final_Poster.pptx")
prs.save(out); print("saved", out)
