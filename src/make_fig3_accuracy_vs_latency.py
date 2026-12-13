import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
# numbers from results/final/final_numbers.json (head method) and results/cost/cost_colab.json (1 thread)
lat = {"M0": (1.081, 1.029, 1.147), "M1": (16.455, 13.514, 17.952), "M2": (1.217, 1.166, 1.269)}
pts = [  # label, model for latency, error, std, marker, filled, color, text offset (pts)
    ("M0 (FP32, no calib.)", "M0", 6.56, 0.08, "o", False, "#555555", (8, 4)),
    ("M0 + calib. (FP32, $k$=9)", "M0", 5.37, 0.05, "o", True, "#555555", (10, -13)),
    ("M1 ResNet-18 (no calib.)", "M1", 5.78, 0.30, "s", False, "#7c3aed", (-10, 8)),
    ("M1 + calib. ($k$=9)", "M1", 3.94, 0.06, "s", True, "#7c3aed", (-10, 8)),
    ("M2 ours (INT8 w., $k$=9)", "M2", 5.44, 0.05, "D", True, "#0891b2", (10, 9)),
]
fig, ax = plt.subplots(figsize=(3.4, 2.55), dpi=200)
for lab, m, e, s, mk, filled, col, off in pts:
    med, q1, q3 = lat[m]
    ax.errorbar(med, e, xerr=[[med - q1], [q3 - med]], yerr=s, fmt=mk, ms=5.5, color=col,
                mfc=col if filled else "white", mec=col, mew=1.6, capsize=2, lw=1)
    ha = "left" if off[0] > 0 else "right"
    ax.annotate(lab, (med, e), xytext=off, textcoords="offset points", fontsize=6.5, ha=ha, va="center", color=col)
ax.set_xscale("log"); ax.set_xlim(0.6, 40); ax.set_ylim(3.5, 7.0)
ax.set_xticks([1, 2, 5, 10, 20]); ax.set_xticklabels(["1", "2", "5", "10", "20"])
ax.set_xlabel("CPU latency, ms per image (log; median, IQR bars)", fontsize=7)
ax.set_ylabel("Mean angular error (°)", fontsize=7)
ax.tick_params(labelsize=6.5); ax.grid(alpha=0.25, lw=0.5)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
plt.tight_layout(); plt.savefig("results/final/fig_accuracy_vs_latency.png"); plt.savefig("report/figures/fig_accuracy_vs_latency.png")
