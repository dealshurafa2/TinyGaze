// TinyGaze browser pipeline: face normalization, model input, angle <-> screen geometry,
// and the M2 "head" personalization (closed-form ridge, same maths as src/m1_m2.py fit_predict).
//
// The normalization copies src/gaze_utils.normalize_face (Zhang, Sugano & Bulling, ETRA 2018):
// a virtual camera looks straight at the face centre from 600 mm with focal 960 (scaled to a
// 128 px crop) and with the head's x-axis horizontal. In the browser we do not have the dataset's
// calibrated camera or 3D head pose, so we estimate them from MediaPipe Face Landmarker:
//   - camera focal length: assumed from a typical webcam field of view (FOCAL_RATIO * width)
//   - face centre: mean of the 4 eye corners + 2 mouth corners (as in MPIIFaceGaze), at a depth
//     estimated from the distance between the outer eye corners (AVG_EYE_SPAN_MM)
//   - head x-axis: from the left/right eye centres in MediaPipe's 3D landmarks
// These estimates are why the live demo is less accurate than the paper numbers.

export const SIZE_STORE = 128;   // prepare_data.py SIZE
export const CROP = 120;         // train_m0.to_input eval: centre crop 120 px
export const SIZE_IN = 112;      // model input size
const FOCAL_NORM = 960, DIST_NORM = 600;
export const FOCAL_RATIO = 0.85;     // f ~ 0.85 * width  (about 60 degree horizontal FOV)
export const AVG_EYE_SPAN_MM = 90;   // outer eye corner distance of an average adult
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

// MediaPipe face mesh indices (subject's right eye is on the LEFT of a non-mirrored image)
export const LM = { rOuter: 33, rInner: 133, lInner: 362, lOuter: 263, mouthR: 61, mouthL: 291 };

// ------------------------------------------------------------------ small linear algebra
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scale = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a) => Math.hypot(a[0], a[1], a[2]);
const unit = (a) => scale(a, 1 / norm(a));
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
function matmul3(A, B) {
  const C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++)
    C[i][j] = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j];
  return C;
}
const matvec3 = (A, v) => [dot(A[0], v), dot(A[1], v), dot(A[2], v)];
const transpose3 = (A) => [[A[0][0], A[1][0], A[2][0]], [A[0][1], A[1][1], A[2][1]], [A[0][2], A[1][2], A[2][2]]];
function inv3(m) {
  const [a, b, c] = m[0], [d, e, f] = m[1], [g, h, i] = m[2];
  const A = e * i - f * h, B = -(d * i - f * g), C = d * h - e * g;
  const det = a * A + b * B + c * C;
  return [[A / det, -(b * i - c * h) / det, (b * f - c * e) / det],
          [B / det, (a * i - c * g) / det, -(a * f - c * d) / det],
          [C / det, -(a * h - b * g) / det, (a * e - b * d) / det]];
}

// ------------------------------------------------------------------ angles (gaze_utils.py)
export function pitchyawToVector(p, y) {
  return [-Math.cos(p) * Math.sin(y), -Math.sin(p), -Math.cos(p) * Math.cos(y)];
}
export function vectorToPitchyaw(v) {
  const u = unit(v);
  return [Math.asin(-u[1]), Math.atan2(-u[0], -u[2])];
}
export function angularErrorDeg(a, b) {
  const c = Math.min(1, Math.max(-1, dot(pitchyawToVector(a[0], a[1]), pitchyawToVector(b[0], b[1]))));
  return (Math.acos(c) * 180) / Math.PI;
}

// ------------------------------------------------------------------ normalization
/** landmarks: MediaPipe normalized landmarks of one face; W,H: frame size in px.
 *  Returns {M (3x3 homography frame->128 crop), R (camera->normalized rotation), fc (face centre mm)} */
export function estimateNormalization(landmarks, W, H) {
  const f = FOCAL_RATIO * W;
  const K = [[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]];
  const px = (i) => [landmarks[i].x * W, landmarks[i].y * H];
  const p3 = (i) => [landmarks[i].x * W, landmarks[i].y * H, landmarks[i].z * W];

  const ids = [LM.rOuter, LM.rInner, LM.lInner, LM.lOuter, LM.mouthR, LM.mouthL];
  let cx = 0, cy = 0;
  for (const i of ids) { const p = px(i); cx += p[0]; cy += p[1]; }
  cx /= ids.length; cy /= ids.length;

  const span = norm(sub(p3(LM.lOuter), p3(LM.rOuter)));       // eye span in px (3D, so yaw-corrected)
  const Z = (f * AVG_EYE_SPAN_MM) / span;                     // depth of the face centre (mm)
  const fc = [((cx - W / 2) / f) * Z, ((cy - H / 2) / f) * Z, Z];

  const rEye = scale(add(p3(LM.rOuter), p3(LM.rInner)), 0.5);
  const lEye = scale(add(p3(LM.lOuter), p3(LM.lInner)), 0.5);
  const hx = unit(sub(lEye, rEye));                           // head x-axis (image right for a frontal face)

  const dist = norm(fc);
  const forward = scale(fc, 1 / dist);
  const down = unit(cross(forward, hx));
  const right = unit(cross(down, forward));
  const R = [right, down, forward];

  const focal = (FOCAL_NORM * SIZE_STORE) / 224;
  const Cn = [[focal, 0, SIZE_STORE / 2], [0, focal, SIZE_STORE / 2], [0, 0, 1]];
  const S = [[1, 0, 0], [0, 1, 0], [0, 0, DIST_NORM / dist]];
  const M = matmul3(matmul3(matmul3(Cn, S), R), inv3(K));
  return { M, Minv: inv3(M), R, fc, Z };
}

/** Warp the frame into the model input: 128 px normalized crop -> centre 120 -> 112 px,
 *  ImageNet normalization, NCHW float32. Also returns an RGBA preview of the 112 px crop.
 *  Uses 2x2 supersampling with bilinear taps as a cheap stand-in for antialiased resizing. */
export function buildInput(frame, W, H, Minv, out = new Float32Array(3 * SIZE_IN * SIZE_IN), preview = null) {
  const src = frame.data, plane = SIZE_IN * SIZE_IN;
  const step = CROP / SIZE_IN, off = (SIZE_STORE - CROP) / 2;
  const sub2 = [0.25, 0.75];
  for (let j = 0; j < SIZE_IN; j++) {
    for (let i = 0; i < SIZE_IN; i++) {
      let r = 0, g = 0, b = 0;
      for (const sy of sub2) for (const sx of sub2) {
        const u = off + (i + sx) * step, v = off + (j + sy) * step;     // continuous coords in 128 crop
        const X = Minv[0][0] * u + Minv[0][1] * v + Minv[0][2];
        const Y = Minv[1][0] * u + Minv[1][1] * v + Minv[1][2];
        const Zh = Minv[2][0] * u + Minv[2][1] * v + Minv[2][2];
        const x = X / Zh - 0.5, y = Y / Zh - 0.5;                      // pixel centres at +0.5
        const x0 = Math.floor(x), y0 = Math.floor(y), ax = x - x0, ay = y - y0;
        if (x0 < 0 || y0 < 0 || x0 + 1 >= W || y0 + 1 >= H) continue;   // outside = black (like warpPerspective)
        const k00 = (y0 * W + x0) * 4, k01 = k00 + 4, k10 = k00 + W * 4, k11 = k10 + 4;
        const w00 = (1 - ax) * (1 - ay), w01 = ax * (1 - ay), w10 = (1 - ax) * ay, w11 = ax * ay;
        r += src[k00] * w00 + src[k01] * w01 + src[k10] * w10 + src[k11] * w11;
        g += src[k00 + 1] * w00 + src[k01 + 1] * w01 + src[k10 + 1] * w10 + src[k11 + 1] * w11;
        b += src[k00 + 2] * w00 + src[k01 + 2] * w01 + src[k10 + 2] * w10 + src[k11 + 2] * w11;
      }
      r /= 4; g /= 4; b /= 4;
      const k = j * SIZE_IN + i;
      out[k] = (r / 255 - MEAN[0]) / STD[0];
      out[plane + k] = (g / 255 - MEAN[1]) / STD[1];
      out[2 * plane + k] = (b / 255 - MEAN[2]) / STD[2];
      if (preview) { const q = k * 4; preview[q] = r; preview[q + 1] = g; preview[q + 2] = b; preview[q + 3] = 255; }
    }
  }
  return out;
}

// ------------------------------------------------------------------ screen geometry
/** Physical screen model: camera at the top centre of the screen, screen in the camera's z = 0
 *  plane, x to the camera's right (= the user's left), y down. Units: mm and CSS px. */
export class Screen {
  constructor(widthPx, heightPx, diagInches, camAboveMm = 8) {
    this.wPx = widthPx; this.hPx = heightPx;
    const diagMm = diagInches * 25.4;
    this.mmPerPx = diagMm / Math.hypot(widthPx, heightPx);
    this.camAbove = camAboveMm;
  }
  pxToCam(u, v) { return [(this.wPx / 2 - u) * this.mmPerPx, this.camAbove + v * this.mmPerPx, 0]; }
  camToPx(P) { return [this.wPx / 2 - P[0] / this.mmPerPx, (P[1] - this.camAbove) / this.mmPerPx]; }
  /** gaze label (normalized-camera pitch/yaw) for a target pixel, like normalize_face does for the dataset */
  labelFor(u, v, norm) { return vectorToPitchyaw(matvec3(norm.R, sub(this.pxToCam(u, v), norm.fc))); }
  /** where a predicted gaze (normalized-camera pitch/yaw) hits the screen, in px */
  hit(py, norm) {
    const g = matvec3(transpose3(norm.R), pitchyawToVector(py[0], py[1]));
    if (Math.abs(g[2]) < 1e-6) return null;
    const t = -norm.fc[2] / g[2];
    if (t <= 0) return null;
    return this.camToPx(add(norm.fc, scale(g, t)));
  }
}

// ------------------------------------------------------------------ M2 head personalization
/** Base head: (pitch, yaw) = W f + b  with W (2 x D). */
export function baseHead(head, feat) {
  const D = head.dim, W = head.W;
  let p = head.b[0], y = head.b[1];
  for (let d = 0; d < D; d++) { p += W[d] * feat[d]; y += W[D + d] * feat[d]; }
  return [p, y];
}

/** "head" method from m1_m2.fit_predict: shrunk mean offset + ridge of the centred residual on the
 *  centred features (kernel form). F: k feature vectors, B: k base preds, Y: k labels. */
export function fitPersonalHead(F, B, Y, lam, lamB = 0) {
  const k = F.length, D = F[0].length;
  const Rres = Y.map((y, i) => [y[0] - B[i][0], y[1] - B[i][1]]);
  const off = [0, 0];
  for (const r of Rres) { off[0] += r[0]; off[1] += r[1]; }
  const mR = [off[0] / k, off[1] / k];
  off[0] /= k + lamB; off[1] /= k + lamB;
  const Rc = Rres.map((r) => [r[0] - mR[0], r[1] - mR[1]]);
  const mu = new Float64Array(D);
  for (const f of F) for (let d = 0; d < D; d++) mu[d] += f[d] / k;
  const Fc = F.map((f) => { const c = new Float64Array(D); for (let d = 0; d < D; d++) c[d] = f[d] - mu[d]; return c; });
  // Gram matrix + lam I, solve for alpha (k x 2)
  const G = Array.from({ length: k }, (_, i) => Array.from({ length: k }, (_, j) => {
    let s = 0; for (let d = 0; d < D; d++) s += Fc[i][d] * Fc[j][d]; return s + (i === j ? lam : 0);
  }));
  const alpha = solve(G, Rc);
  const Wd = new Float64Array(2 * D);      // [pitch(D), yaw(D)]
  for (let i = 0; i < k; i++) for (let d = 0; d < D; d++) {
    Wd[d] += Fc[i][d] * alpha[i][0]; Wd[D + d] += Fc[i][d] * alpha[i][1];
  }
  return { mu, Wd, off, D, lam };
}
export function applyPersonalHead(P, feat, base) {
  let p = base[0] + P.off[0], y = base[1] + P.off[1];
  for (let d = 0; d < P.D; d++) { const c = feat[d] - P.mu[d]; p += c * P.Wd[d]; y += c * P.Wd[P.D + d]; }
  return [p, y];
}
// Gaussian elimination with partial pivoting, A (n x n), B (n x m)
function solve(A, B) {
  const n = A.length, m = B[0].length;
  const M = A.map((row, i) => [...row, ...B[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) if (r !== c) {
      const fct = M[r][c] / M[c][c];
      for (let j = c; j < n + m; j++) M[r][j] -= fct * M[c][j];
    }
  }
  return M.map((row, i) => row.slice(n).map((v) => v / M[i][i]));
}
