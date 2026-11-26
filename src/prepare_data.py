"""Step 1: turn the raw MPIIFaceGaze download into small normalized face crops.

What it does, per person p00..p14:
  1. reads pXX/pXX.txt (one line per image: file name, screen point, 6 landmarks,
     head pose, face center, 3D gaze target, which eye) and the camera calibration
     pXX/Calibration/Camera.mat,
  2. undistorts each photo, normalizes it (face rotated/scaled to a canonical
     camera view, see gaze_utils.normalize_face) and crops it to SIZE x SIZE,
  3. saves everything for that person in one file: OUT/pXX.npz
       images  (N, SIZE, SIZE, 3) uint8 RGB
       gaze    (N, 2) float32 [pitch, yaw] radians, in the normalized camera
       head    (N, 2) float32 [pitch, yaw] radians, head pose after normalization
       ids     (N,) str  e.g. "p00/day01/0005.jpg"  (the sample ID we save in splits)
       eye     (N,) "left"/"right" (which eye the original evaluation subset used)
       screen  (N, 2) gaze point on screen in pixels (kept for later on-screen error)
  4. saves OUT/normalization_check.png: 3 random crops per person with the gaze
     drawn as an arrow, so you can eyeball that faces are upright and arrows look right.

Usage (Colab):
  python prepare_data.py --raw /content/MPIIFaceGaze --out /content/drive/MyDrive/CS4085/data/mpiifg_128

Dataset citation: Bulling 2023, DaRUS, doi:10.18419/DARUS-3240; Zhang et al., CVPRW 2017.
"""
import argparse, os, sys
from multiprocessing import Pool

import cv2
import numpy as np
import scipy.io as sio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gaze_utils import PERSONS, normalize_face

SIZE = 128  # we store 128 px; training resizes to 112 or 96 (input-size ablation)


def load_camera(raw, person):
    m = sio.loadmat(os.path.join(raw, person, "Calibration", "Camera.mat"))
    return m["cameraMatrix"].astype(np.float64), m["distCoeffs"].astype(np.float64)


def parse_line(line):
    f = line.split()
    assert len(f) == 28, f"expected 28 fields, got {len(f)}: {line[:80]}"
    v = np.array(f[1:27], dtype=np.float64)
    return dict(path=f[0], screen=v[0:2], landmarks=v[2:14].reshape(6, 2),
                head_rvec=v[14:17], head_tvec=v[17:20], face_center=v[20:23],
                gaze_target=v[23:26], eye=f[27])


def process_person(args):
    raw, out, person, size = args
    cam, dist = load_camera(raw, person)
    with open(os.path.join(raw, person, f"{person}.txt")) as fh:
        rows = [parse_line(l) for l in fh if l.strip()]
    n = len(rows)
    images = np.zeros((n, size, size, 3), np.uint8)
    gaze = np.zeros((n, 2), np.float32); head = np.zeros((n, 2), np.float32)
    ids, eyes, screen = [], [], np.zeros((n, 2), np.float32)
    for i, r in enumerate(rows):
        img = cv2.imread(os.path.join(raw, person, r["path"]))
        if img is None:
            raise FileNotFoundError(os.path.join(raw, person, r["path"]))
        img = cv2.undistort(img, cam, dist)
        face, g, h = normalize_face(img, cam, r["head_rvec"], r["face_center"],
                                    r["gaze_target"], out_size=size)
        images[i] = face[:, :, ::-1]  # BGR -> RGB
        gaze[i], head[i] = g, h
        ids.append(f"{person}/{r['path']}"); eyes.append(r["eye"]); screen[i] = r["screen"]
    np.savez(os.path.join(out, f"{person}.npz"), images=images, gaze=gaze, head=head,
             ids=np.array(ids), eye=np.array(eyes), screen=screen)
    return person, n


def draw_check(out, size, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(len(PERSONS), 3, figsize=(4.5, 1.5 * len(PERSONS)))
    for r, p in enumerate(PERSONS):
        d = np.load(os.path.join(out, f"{p}.npz"))
        for c, i in enumerate(rng.choice(len(d["gaze"]), 3, replace=False)):
            im = d["images"][i].copy(); pitch, yaw = d["gaze"][i]
            cx = cy = size // 2; L = size * 0.4
            dx, dy = -L * np.cos(pitch) * np.sin(yaw), -L * np.sin(pitch)
            cv2.arrowedLine(im, (cx, cy), (int(cx + dx), int(cy + dy)), (255, 0, 0), 2)
            ax = axes[r, c]; ax.imshow(im); ax.axis("off")
            if c == 0: ax.set_title(p, fontsize=7, loc="left")
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="folder containing p00 ... p14")
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=SIZE)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--persons", nargs="*", default=PERSONS)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    todo = [(a.raw, a.out, p, a.size) for p in a.persons
            if not os.path.exists(os.path.join(a.out, f"{p}.npz"))]  # resumable
    with Pool(a.workers) as pool:
        for person, n in pool.imap_unordered(process_person, todo):
            print(f"{person}: {n} samples saved", flush=True)
    if set(a.persons) == set(PERSONS):
        draw_check(a.out, a.size, os.path.join(a.out, "normalization_check.png"))
        print("wrote normalization_check.png  <- open it and check faces/arrows")
