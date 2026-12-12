// TinyGaze live demo: webcam -> MediaPipe Face Landmarker -> face normalization -> INT8 MobileNetV3
// backbone (ONNX Runtime Web) -> gaze head. "Before" = trained head; "After" = M2 head personalized
// from 9 calibration points. Everything runs locally in this browser tab; no video leaves the device.
import {
  estimateNormalization, buildInput, SIZE_IN, Screen, baseHead, fitPersonalHead, applyPersonalHead,
  angularErrorDeg,
} from "./gaze.js";
import { TALK_PAGES, keyboardTiles, speak, beep, hasVoice } from "./boards.js";

const CFG = {
  mediapipe: "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18",
  faceModel: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
  ort: "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/",
  backbone: "models/m2_backbone_int8.onnx",
  head: "models/m2_head.json",
  lambdas: [1, 10, 100, 1000, 10000, 100000],
  calibMs: 1700, calibSkipMs: 650, testMs: 1400, testSkipMs: 550,
  smooth: 0.25,
  dwellMs: 1500, cooldownMs: 900,
};

const $ = (s) => document.querySelector(s);
const state = {
  running: false, busy: false, mode: "before", personal: null, last: null,
  calib: null, test: null, blink: { closedSince: 0 }, fps: 0, inferMs: 0,
  smooth: { before: null, after: null },
  app: "dots", lang: "en", selectBy: "blink", page: 0, group: null, typed: "",
  dwell: { tile: -1, start: 0, until: 0 }, tiles: [],
};
let landmarker, session, head, video, screenModel, frameCanvas, frameCtx, previewCtx, overlay, octx;
const inputBuf = new Float32Array(3 * SIZE_IN * SIZE_IN);
const previewImg = new ImageData(SIZE_IN, SIZE_IN);

function status(msg, kind = "") {
  const el = $("#demo-status"); el.textContent = msg; el.dataset.kind = kind;
}
function hud(msg) { $("#hud-msg").textContent = msg; }

// ------------------------------------------------------------------ loading
async function loadAll() {
  status("Loading face landmark model…");
  const vision = await import(`${CFG.mediapipe}/vision_bundle.mjs`);
  const files = await vision.FilesetResolver.forVisionTasks(`${CFG.mediapipe}/wasm`);
  landmarker = await vision.FaceLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: CFG.faceModel, delegate: "CPU" },
    runningMode: "VIDEO", numFaces: 1, outputFaceBlendshapes: true,
  });
  status("Loading TinyGaze M2 model (1.6 MB)…");
  const ort = await import(`${CFG.ort}ort.wasm.min.mjs`);
  ort.env.wasm.wasmPaths = CFG.ort;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  window.ort = ort;
  const r = await fetch(CFG.head);
  if (!r.ok) throw new Error("model files are missing from this site (models/m2_head.json)");
  head = await r.json();
  session = await ort.InferenceSession.create(CFG.backbone, { executionProviders: ["wasm"] });
}

async function startCamera() {
  status("Asking for camera permission…");
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" }, audio: false,
  });
  video = $("#cam"); video.srcObject = stream; await video.play();
  frameCanvas = document.createElement("canvas");
  frameCanvas.width = video.videoWidth; frameCanvas.height = video.videoHeight;
  frameCtx = frameCanvas.getContext("2d", { willReadFrequently: true });
}

export async function start(app = "dots") {
  document.querySelectorAll(".start").forEach((b) => (b.disabled = true));
  try {
    if (!session) await loadAll();
    await startCamera();
  } catch (e) {
    console.error(e);
    status(`Could not start: ${e.message || e}. You can still read about the model below.`, "error");
    document.querySelectorAll(".start").forEach((b) => (b.disabled = false)); return;
  }
  status("Running. Everything stays on this device.", "ok");
  openStage();
  if (app !== "dots") setApp(app);
}

// ------------------------------------------------------------------ stage
function openStage() {
  const stage = $("#stage");
  stage.hidden = false; document.body.classList.add("staged");
  stage.requestFullscreen?.().catch(() => {});
  overlay = $("#overlay"); octx = overlay.getContext("2d");
  previewCtx = $("#crop").getContext("2d");
  resize(); window.addEventListener("resize", resize);
  state.running = true; state.personal = null; setMode("before"); renderTiles();
  hud("Look around the screen. Press “Calibrate” to personalize the model to your eyes (9 dots).");
  requestAnimationFrame(loop);
}
function closeStage() {
  state.running = false; state.calib = state.test = null;
  $("#stage").hidden = true; document.body.classList.remove("staged");
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
  video?.srcObject?.getTracks().forEach((t) => t.stop());
  document.querySelectorAll(".start").forEach((b) => (b.disabled = false));
  status("Camera stopped.");
}
function resize() {
  overlay.width = innerWidth * devicePixelRatio; overlay.height = innerHeight * devicePixelRatio;
  overlay.style.width = innerWidth + "px"; overlay.style.height = innerHeight + "px";
  const diag = parseFloat($("#screen-size").value);
  screenModel = new Screen(screen.width, screen.height, diag);
}
// page px -> physical screen px (fullscreen: identical)
function stageOffset() {
  if (document.fullscreenElement) return [0, 0];
  return [window.screenX + (window.outerWidth - window.innerWidth) / 2,
          window.screenY + (window.outerHeight - window.innerHeight)];
}
const toScreen = (x, y) => { const o = stageOffset(); return [x + o[0], y + o[1]]; };
const toPage = (p) => { const o = stageOffset(); return [p[0] - o[0], p[1] - o[1]]; };

function setMode(m) {
  if (m !== "before" && !state.personal) m = "before";
  state.mode = m;
  document.querySelectorAll("[data-mode]").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === m);
    b.disabled = b.dataset.mode !== "before" && !state.personal;
  });
}

// ------------------------------------------------------------------ main loop
let lastT = performance.now();
async function loop() {
  if (!state.running) return;
  requestAnimationFrame(loop);
  if (state.busy || video.readyState < 2) return;
  state.busy = true;
  try { await step(); } catch (e) { console.error(e); } finally { state.busy = false; }
}

async function step() {
  const now = performance.now();
  const W = frameCanvas.width, H = frameCanvas.height;
  const res = landmarker.detectForVideo(video, now);
  // mirrored camera preview
  const pv = $("#pv").getContext("2d");
  pv.save(); pv.scale(-1, 1); pv.drawImage(video, -pv.canvas.width, 0, pv.canvas.width, pv.canvas.height); pv.restore();
  if (!res.faceLandmarks?.length) {
    state.last = null; draw(); hud(state.calib ? "Face lost. Keep your head in view." : "No face found. Sit about an arm’s length from the screen with your face lit.");
    return;
  }
  const lms = res.faceLandmarks[0];
  frameCtx.drawImage(video, 0, 0, W, H);
  const frame = frameCtx.getImageData(0, 0, W, H);
  const nrm = estimateNormalization(lms, W, H);
  buildInput(frame, W, H, nrm.Minv, inputBuf, previewImg.data);
  previewCtx.putImageData(previewImg, 0, 0);

  const t0 = performance.now();
  const out = await session.run({ image: new window.ort.Tensor("float32", inputBuf, [1, 3, SIZE_IN, SIZE_IN]) });
  const feat = out.feat.data;
  state.inferMs = 0.9 * state.inferMs + 0.1 * (performance.now() - t0);
  const base = baseHead(head, feat);
  const after = state.personal ? applyPersonalHead(state.personal, feat, base) : null;
  state.last = { feat: Float64Array.from(feat), base, after, nrm };
  state.fps = 0.9 * state.fps + 0.1 * (1000 / Math.max(1, now - lastT)); lastT = now;

  for (const [key, py] of [["before", base], ["after", after]]) {
    if (!py) { state.smooth[key] = null; continue; }
    const hit = screenModel.hit(py, nrm);
    if (!hit) continue;
    const p = toPage(hit);
    const s = state.smooth[key];
    state.smooth[key] = s ? [s[0] + CFG.smooth * (p[0] - s[0]), s[1] + CFG.smooth * (p[1] - s[1])] : p;
  }
  if (state.calib) collect(state.calib, now);
  if (state.test) collect(state.test, now);
  blink(res, now);
  draw();
  $("#hud-stats").textContent = `${state.fps.toFixed(0)} fps · model ${state.inferMs.toFixed(1)} ms · face ≈ ${(nrm.Z / 10).toFixed(0)} cm away`;
}

// ------------------------------------------------------------------ drawing
const COLORS = { before: "#ff7a59", after: "#38e1ff" };
function activePoint() {
  const k = state.mode === "before" ? "before" : "after";
  return state.smooth[k];
}
function draw() {
  const d = devicePixelRatio;
  octx.setTransform(d, 0, 0, d, 0, 0);
  octx.clearRect(0, 0, innerWidth, innerHeight);
  // grid highlight
  const tiles = document.querySelectorAll(".tile");
  const p = state.calib || state.test ? null : activePoint();
  let idx = -1;
  if (p) {
    // nearest tile (a gaze point slightly off-grid, e.g. on the top bar, still picks the closest tile)
    let best = Infinity;
    tiles.forEach((t, i) => {
      const r = t.getBoundingClientRect();
      const dx = Math.max(r.left - p[0], 0, p[0] - r.right), dy = Math.max(r.top - p[1], 0, p[1] - r.bottom);
      const dd = Math.hypot(dx, dy);
      if (dd < best) { best = dd; idx = i; }
    });
  }
  tiles.forEach((t, i) => t.classList.toggle("hot", i === idx));
  state.hotTile = idx;
  dwell(idx);
  // calibration / test target
  const task = state.calib || state.test;
  if (task && task.i < task.points.length) {
    const [x, y] = task.points[task.i];
    const tt = Math.min(1, (performance.now() - task.t0) / task.ms);
    octx.beginPath(); octx.arc(x, y, 22 * (1 - tt) + 6, 0, 2 * Math.PI);
    octx.strokeStyle = "#ffffff"; octx.lineWidth = 3; octx.stroke();
    octx.beginPath(); octx.arc(x, y, 5, 0, 2 * Math.PI); octx.fillStyle = "#ffd166"; octx.fill();
  }
  if (task) return;
  // gaze dots
  const show = state.mode === "both" ? ["before", "after"] : [state.mode];
  for (const k of show) {
    const q = state.smooth[k]; if (!q) continue;
    const x = Math.min(innerWidth - 10, Math.max(10, q[0])), y = Math.min(innerHeight - 10, Math.max(10, q[1]));
    octx.strokeStyle = COLORS[k] + "88"; octx.lineWidth = 3; octx.beginPath(); octx.arc(x, y, 28, 0, 2 * Math.PI); octx.stroke();
    octx.fillStyle = COLORS[k]; octx.beginPath(); octx.arc(x, y, 9, 0, 2 * Math.PI); octx.fill();
    if (state.app !== "dots") continue;
    octx.font = "600 13px Inter, system-ui, sans-serif"; octx.fillStyle = "#e8ecff";
    octx.fillText(k === "before" ? "before calibration" : "after calibration (M2)", x + 14, y - 12);
  }
}

// ------------------------------------------------------------------ calibration & accuracy test
function gridPoints(fr) {
  const xs = [fr, 0.5, 1 - fr], pts = [];
  for (const y of xs) for (const x of xs) pts.push([x * innerWidth, y * innerHeight]);
  return pts;
}
function shuffle(a) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }

function startTask(kind) {
  if (state.calib || state.test) return;
  const pts = kind === "calib" ? shuffle(gridPoints(0.1))
    : shuffle([[0.3, 0.3], [0.7, 0.3], [0.5, 0.55], [0.3, 0.75], [0.7, 0.75]].map(([x, y]) => [x * innerWidth, y * innerHeight]));
  const task = { kind, points: pts, i: 0, t0: performance.now(), samples: pts.map(() => []),
    ms: kind === "calib" ? CFG.calibMs : CFG.testMs, skip: kind === "calib" ? CFG.calibSkipMs : CFG.testSkipMs };
  state[kind === "calib" ? "calib" : "test"] = task;
  document.body.classList.add("tasking");
  hud(kind === "calib" ? "Follow the yellow dot with your eyes. Keep your head still." : "Accuracy test: look at each dot.");
}
function collect(task, now) {
  const L = state.last;
  if (task.i >= task.points.length) return;
  const el = now - task.t0;
  if (L && el > task.skip) {
    const [u, v] = toScreen(...task.points[task.i]);
    task.samples[task.i].push({ feat: L.feat, base: L.base, label: screenModel.labelFor(u, v, L.nrm), nrm: L.nrm, uv: [u, v] });
  }
  if (el > task.ms) { task.i++; task.t0 = now; if (task.i >= task.points.length) finishTask(task); }
}
function meanVec(arr, D) { const m = new Float64Array(D); for (const a of arr) for (let d = 0; d < D; d++) m[d] += a[d] / arr.length; return m; }

function finishTask(task) {
  document.body.classList.remove("tasking");
  if (task.kind === "calib") {
    state.calib = null;
    const good = task.samples.filter((s) => s.length >= 3);
    if (good.length < 6) { hud("Calibration failed: your face was not visible on enough dots. Try again."); return; }
    // one calibration sample per dot (average of its frames), as in the paper's k = 9
    const F = good.map((s) => meanVec(s.map((x) => x.feat), head.dim));
    const B = good.map((s) => Array.from(meanVec(s.map((x) => x.base), 2)));
    const Y = good.map((s) => Array.from(meanVec(s.map((x) => x.label), 2)));
    // choose lambda by leave-one-dot-out on the calibration dots
    let best = null;
    for (const lam of CFG.lambdas) {
      let e = 0;
      for (let i = 0; i < F.length; i++) {
        const tr = (a) => a.filter((_, j) => j !== i);
        const P = fitPersonalHead(tr(F), tr(B), tr(Y), lam);
        e += angularErrorDeg(applyPersonalHead(P, F[i], B[i]), Y[i]);
      }
      e /= F.length;
      if (!best || e < best.e) best = { lam, e };
    }
    state.personal = fitPersonalHead(F, B, Y, best.lam);
    const before = Y.reduce((s, y, i) => s + angularErrorDeg(B[i], y), 0) / Y.length;
    state.smooth.after = null;
    setMode("after");
    hud(`Calibrated on ${F.length} dots (λ = ${best.lam}). Held-out error on the dots: ${before.toFixed(1)}° before → ${best.e.toFixed(1)}° after. Try “Test accuracy”.`);
  } else {
    state.test = null;
    const all = task.samples.flat();
    if (all.length < 10) { hud("Test failed: your face was not visible. Try again."); return; }
    const err = (k) => all.reduce((s, x) => s + angularErrorDeg(k === "before" ? x.base : applyPersonalHead(state.personal, x.feat, x.base), x.label), 0) / all.length;
    const px = (k) => all.reduce((s, x) => {
      const py = k === "before" ? x.base : applyPersonalHead(state.personal, x.feat, x.base);
      const h = screenModel.hit(py, x.nrm); return s + (h ? Math.hypot(h[0] - x.uv[0], h[1] - x.uv[1]) : 0);
    }, 0) / all.length;
    const b = err("before"), bp = px("before");
    let msg = `Accuracy on 5 new dots: before calibration ${b.toFixed(1)}° (≈${bp.toFixed(0)} px)`;
    if (state.personal) {
      const a = err("after"), ap = px("after");
      msg += ` → after calibration ${a.toFixed(1)}° (≈${ap.toFixed(0)} px), ${(((b - a) / b) * 100).toFixed(0)}% lower.`;
    } else msg += ". Calibrate first to compare.";
    hud(msg + " (Paper, MPIIFaceGaze: 6.6° → 5.4°.)");
  }
}

// ------------------------------------------------------------------ blink to click
function blink(res, now) {
  const bs = res.faceBlendshapes?.[0]?.categories; if (!bs || state.calib || state.test) return;
  const get = (n) => bs.find((c) => c.categoryName === n)?.score ?? 0;
  const closed = get("eyeBlinkLeft") > 0.55 && get("eyeBlinkRight") > 0.55;
  const b = state.blink;
  if (closed && !b.closedSince) { b.closedSince = now; b.tile = state.hotTile; }   // gaze is unreliable while eyes are shut
  if (!closed && b.closedSince) {
    const dur = now - b.closedSince; b.closedSince = 0;
    if (state.selectBy === "blink" && dur > 350 && dur < 1500 && b.tile >= 0) select(b.tile);  // deliberate long blink = click
  }
  document.body.classList.toggle("eyes-closed", !!b.closedSince && now - b.closedSince > 350);
}

// ------------------------------------------------------------------ dwell to click
function dwell(idx) {
  // Each tile accumulates looking time and loses it twice as fast when not looked at, so a gaze that
  // briefly slips off a tile does not restart the countdown.
  const d = state.dwell, now = performance.now();
  const dt = Math.min(200, now - (d.last || now)); d.last = now;
  d.acc = d.acc || new Array(9).fill(0);
  const tiles = document.querySelectorAll(".tile");
  const active = state.selectBy === "dwell" && !state.blink.closedSince && now >= d.until && !state.calib && !state.test;
  if (idx !== d.lastSel) d.lastSel = -1;          // after a selection, look away before the same tile fires again
  for (let i = 0; i < 9; i++) {
    d.acc[i] = !active || i === d.lastSel ? 0 : i === idx ? d.acc[i] + dt : Math.max(0, d.acc[i] - 2 * dt);
    tiles[i]?.style.setProperty("--p", Math.min(1, d.acc[i] / CFG.dwellMs));
  }
  if (active && idx >= 0 && d.acc[idx] >= CFG.dwellMs) { d.acc.fill(0); d.until = now + CFG.cooldownMs; d.lastSel = idx; select(idx); }
}

// ------------------------------------------------------------------ gaze apps: dots / talk board / keyboard
function currentTiles() {
  if (state.app === "talk") return TALK_PAGES[state.page];
  if (state.app === "keys") return keyboardTiles(state.group);
  return Array.from({ length: 9 }, () => ({ counter: true }));
}
function renderTiles() {
  state.tiles = currentTiles();
  const els = document.querySelectorAll(".tile");
  els.forEach((el, i) => {
    const t = state.tiles[i] || { empty: true };
    el.className = "tile" + (t.empty ? " empty" : "") + (t.urgent ? " urgent" : "") + (t.big ? " big" : "") + (t.huge ? " huge" : "");
    const lbl = t.label ? (t.label[state.lang] || t.label.en) : "";
    el.innerHTML = t.counter ? "<b></b>" : t.empty ? "" :
      `<span class="lbl" dir="auto">${lbl}</span>`;
  });
  document.body.dataset.app = state.app;
  $("#typed").textContent = state.typed;
  document.querySelectorAll("[data-app]").forEach((b) => b.classList.toggle("active", b.dataset.app === state.app));
  document.querySelectorAll("[data-lang]").forEach((b) => b.classList.toggle("active", b.dataset.lang === state.lang));
  document.querySelectorAll("[data-select]").forEach((b) => b.classList.toggle("active", b.dataset.select === state.selectBy));
}
function flash(i, cls = "clicked") {
  const t = document.querySelectorAll(".tile")[i]; if (!t) return;
  t.classList.remove(cls); void t.offsetWidth; t.classList.add(cls);
}
function select(i) {
  const t = state.tiles[i]; if (!t || t.empty) return;
  if (t.counter) {
    const n = document.querySelectorAll(".tile")[i].querySelector("b"); n.textContent = String((+n.textContent || 0) + 1);
    flash(i); return;
  }
  if (t.say) {
    const text = t.say[state.lang] || t.say.en;
    if (t.urgent) beep();
    const ok = speak(text, state.lang, t.urgent ? 2 : 1);
    if (!ok) hud(`No ${state.lang === "ar" ? "Arabic " : ""}voice is installed on this computer, so the phrase is shown instead: “${text}”`);
    else hud(`Speaking: “${text}”`);
    flash(i, t.urgent ? "alarm" : "clicked"); return;
  }
  if (t.page != null) { state.page = t.page; renderTiles(); return; }
  if (t.group != null) { state.group = t.group; renderTiles(); return; }
  if (t.back) { state.group = null; renderTiles(); return; }
  if (t.key != null) { state.typed += t.key; state.group = null; renderTiles(); flash(i); return; }
  if (t.del) { state.typed = state.typed.slice(0, -1); renderTiles(); flash(i); return; }
  if (t.clear) { state.typed = ""; state.group = null; renderTiles(); return; }
  if (t.speak) { speak(state.typed.toLowerCase(), "en"); hud(`Speaking: “${state.typed}”`); flash(i); }
}
function setApp(app) {
  state.app = app; state.page = 0; state.group = null; renderTiles();
  const tips = {
    dots: "Gaze dots: look around. The highlighted tile is where the model thinks you are looking.",
    talk: `Talk board: look at a phrase, then ${state.selectBy === "blink" ? "close your eyes for about half a second" : "keep looking for 1.5 s"} to say it out loud.`,
    keys: "Keyboard: pick a letter group, then the letter. “Speak” reads your sentence aloud.",
  };
  hud(tips[app] + (state.personal ? "" : " Calibrate first for better aim."));
}

// ------------------------------------------------------------------ wiring
export function init() {
  document.querySelectorAll(".start").forEach((b) => b.addEventListener("click", () => start(b.dataset.start || "dots")));
  $("#btn-exit").addEventListener("click", closeStage);
  // Hide the camera / face previews, e.g. for screen recordings (also via ?nocam=1 in the URL)
  const setNoCam = (on) => { document.body.classList.toggle("nocam", on); $("#btn-cam").textContent = on ? "Show camera" : "Hide camera"; };
  setNoCam(new URLSearchParams(location.search).has("nocam"));
  $("#btn-cam").addEventListener("click", () => setNoCam(!document.body.classList.contains("nocam")));
  $("#btn-calib").addEventListener("click", () => startTask("calib"));
  $("#btn-test").addEventListener("click", () => startTask("test"));
  $("#screen-size").addEventListener("change", () => { if (overlay) resize(); });
  document.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));
  document.querySelectorAll("[data-app]").forEach((b) => b.addEventListener("click", () => setApp(b.dataset.app)));
  document.querySelectorAll("[data-lang]").forEach((b) => b.addEventListener("click", () => {
    state.lang = b.dataset.lang; renderTiles();
    if (!hasVoice(state.lang)) hud(state.lang === "ar" ? "No Arabic voice found on this computer: phrases will be shown but may not be spoken. (Windows: Settings → Time & language → Speech → add Arabic.)" : "");
  }));
  document.querySelectorAll("[data-select]").forEach((b) => b.addEventListener("click", () => { state.selectBy = b.dataset.select; renderTiles(); setApp(state.app); }));
  // mouse fallback so the boards can be tried without a camera-calibrated gaze
  document.querySelectorAll(".tile").forEach((el, i) => el.addEventListener("click", () => select(i)));
  if ("speechSynthesis" in window) speechSynthesis.getVoices();
  document.addEventListener("keydown", (e) => {
    if ($("#stage").hidden) return;
    if (e.key === "Escape" && !document.fullscreenElement) closeStage();
    if (e.key === "c") startTask("calib");
    if (e.key === "t") startTask("test");
  });
  if (!navigator.mediaDevices?.getUserMedia) status("This browser cannot open the webcam. Try Chrome, Edge or Firefox on a laptop.", "error");
}
window.TinyGazeDemo = { CFG, state };
init();
