"""Step 2: dataset statistics, leakage/duplicate checks, and the saved splits.

Splits (leave-one-person-out, LOPO):
  fold k: test person = p_k, validation person = p_{(k+1) mod 15}, train = the other 13.
  So no person ever appears in two of train/val/test in the same fold (no leakage),
  validation is used to pick epochs/hyper-parameters, and test is only for final numbers.
  The exact sample IDs for every fold are written to splits/lopo_splits.json.

Statistics written to OUT_DIR:
  dataset_stats.csv      per person: #samples, #days, left/right eye, gaze & head ranges
  fig_samples_per_person.png, fig_gaze_distribution.png, fig_head_distribution.png
  duplicates.txt         exact duplicate crops (same pixels) and near-duplicates

Usage:
  python make_splits_and_stats.py --data /content/drive/MyDrive/CS4085/data/mpiifg_128 --out results/data
"""
import argparse, hashlib, json, os, sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gaze_utils import PERSONS

VAL_OFFSET = 1  # validation person = next person after the test person


def lopo_folds():
    folds = []
    for k, test in enumerate(PERSONS):
        val = PERSONS[(k + VAL_OFFSET) % len(PERSONS)]
        train = [p for p in PERSONS if p not in (test, val)]
        folds.append(dict(fold=k, test=[test], val=[val], train=train))
    return folds


def main(data, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    D = {p: np.load(os.path.join(data, f"{p}.npz")) for p in PERSONS}
    ids = {p: [str(s) for s in D[p]["ids"]] for p in PERSONS}

    # ---- splits with sample IDs
    folds = lopo_folds()
    for f in folds:
        sets = {k: set(f[k]) for k in ("train", "val", "test")}
        assert not (sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"])
        f["n"] = {k: sum(len(ids[p]) for p in f[k]) for k in ("train", "val", "test")}
    split_file = os.path.join(out, "lopo_splits.json")
    with open(split_file, "w") as fh:
        json.dump(dict(scheme="leave-one-person-out; val=(test+1) mod 15", folds=folds,
                       sample_ids=ids), fh)
    print(f"saved {len(folds)} folds -> {split_file}")

    # ---- per-person table
    deg = np.rad2deg
    rows = ["person,samples,days,left_eye,right_eye,gaze_pitch_min,gaze_pitch_max,"
            "gaze_yaw_min,gaze_yaw_max,head_pitch_min,head_pitch_max,head_yaw_min,head_yaw_max"]
    for p in PERSONS:
        g, h = deg(D[p]["gaze"]), deg(D[p]["head"])
        days = len({s.split("/")[1] for s in ids[p]})
        eye = [str(e) for e in D[p]["eye"]]
        rows.append(f"{p},{len(g)},{days},{eye.count('left')},{eye.count('right')},"
                    f"{g[:,0].min():.1f},{g[:,0].max():.1f},{g[:,1].min():.1f},{g[:,1].max():.1f},"
                    f"{h[:,0].min():.1f},{h[:,0].max():.1f},{h[:,1].min():.1f},{h[:,1].max():.1f}")
    with open(os.path.join(out, "dataset_stats.csv"), "w") as fh:
        fh.write("\n".join(rows) + "\n")
    print("\n".join(rows))

    # ---- figures
    counts = [len(ids[p]) for p in PERSONS]
    plt.figure(figsize=(6, 3)); plt.bar(PERSONS, counts, color="#4C72B0")
    plt.ylabel("samples"); plt.title("Samples per person (MPIIFaceGaze)"); plt.xticks(rotation=45)
    plt.tight_layout(); plt.savefig(os.path.join(out, "fig_samples_per_person.png"), dpi=150); plt.close()

    for key, name in (("gaze", "gaze"), ("head", "head pose")):
        allv = deg(np.concatenate([D[p][key] for p in PERSONS]))
        plt.figure(figsize=(4.2, 4))
        plt.hist2d(allv[:, 1], allv[:, 0], bins=60, cmap="Blues")
        plt.xlabel("yaw (deg)"); plt.ylabel("pitch (deg)"); plt.colorbar(label="samples")
        plt.title(f"{name} distribution, all 15 people"); plt.tight_layout()
        plt.savefig(os.path.join(out, f"fig_{key}_distribution.png"), dpi=150); plt.close()

    # ---- duplicates: exact (same bytes) and near (same 8x8 grey thumbnail hash)
    exact, near = defaultdict(list), defaultdict(list)
    for p in PERSONS:
        im = D[p]["images"]
        for i in range(len(im)):
            exact[hashlib.md5(im[i].tobytes()).hexdigest()].append(ids[p][i])
            small = im[i].mean(2)[::16, ::16]  # 8x8 for 128 px crops
            near[(small > small.mean()).tobytes()].append(ids[p][i])
    ex = [v for v in exact.values() if len(v) > 1]
    nr = [v for v in near.values() if len(v) > 1]
    cross = [v for v in ex if len({s.split("/")[0] for s in v}) > 1]
    with open(os.path.join(out, "duplicates.txt"), "w") as fh:
        fh.write(f"exact duplicate groups: {len(ex)}\n")
        fh.write(f"exact duplicates shared between different people (leakage risk): {len(cross)}\n")
        fh.write(f"near-duplicate groups (8x8 average hash, rough): {len(nr)}\n")
        fh.write("Near-duplicates inside one person are expected (consecutive webcam frames) and are\n"
                 "harmless under LOPO, because a person is never in train and test at once.\n\n")
        for v in ex[:50]: fh.write("EXACT " + " ".join(v) + "\n")
    print(f"exact dup groups={len(ex)}, cross-person={len(cross)}, near-dup groups={len(nr)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", default="results/data")
    a = ap.parse_args(); main(a.data, a.out)
