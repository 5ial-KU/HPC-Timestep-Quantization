import csv
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

out = Path("results/final_figures")
out.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300
})

def save(fig, name):
    fig.tight_layout()
    for ext in ["png", "svg"]:
        fig.savefig(out / f"{name}.{ext}",
                    bbox_inches="tight",
                    facecolor="white")
    plt.close(fig)
    print("Saved:", name)

with open("results/geneval_scores/final_comparison.csv") as f:
    rows = {r["method"]: r for r in csv.DictReader(f)}

keys = ["FP16", "FP8", "Ours_15", "Ours_30",
        "Q-Diffusion_W8A8"]

names = ["FP16", "FP8", "Ours 15", "Ours 30",
         "Q-Diffusion"]

colors = ["#64748b", "#9575cd", "#16856b",
          "#37a88b", "#e58a42"]

lat = np.array([
    float(rows[k]["mean_latency_s"]) for k in keys
])

acc = np.array([
    float(rows[k]["geneval_score"])*100 for k in keys
])

std = np.array([
    float(rows[k]["std_latency_s"]) for k in keys
])

# Figure 1: COCO timestep sensitivity
with open("results/coco_calibration/summary.csv") as f:
    data = list(csv.DictReader(f))

windows = [
    r for r in data if r["method"].startswith("steps_")
]

assert len(windows) == 10

windows.sort(key=lambda r: r["method"])

labels = [
    r["method"].replace("steps_", "").replace("_", "-")
    for r in windows
]

mse = [float(r["mean_MSE"]) for r in windows]

fig, ax = plt.subplots(figsize=(8.4, 4.2))
ax.bar(labels, mse, color=[
    "#16856b" if i in [6, 7, 8] else "#64748b"
    for i in range(10)
])
ax.set_yscale("log")
ax.set_ylabel("Mean image MSE (log scale)")
ax.set_xlabel("FP8 denoising-step window")
ax.set_title("Timestep Sensitivity — MS COCO Calibration")
ax.grid(axis="y", alpha=.2)
save(fig, "01_timestep_sensitivity")

# Figure 2: Precision schedules
schedule = np.zeros((4, 50))
schedule[1, :] = 1
schedule[2, 35:] = 1
schedule[3, 20:] = 1

fig, ax = plt.subplots(figsize=(9, 3))
ax.imshow(schedule, aspect="auto",
          cmap=ListedColormap(["#4682b4", "#ed9648"]),
          vmin=0, vmax=1)

ax.set_yticks(range(4),
              ["FP16", "FP8", "Ours 15", "Ours 30"])
ax.set_xticks([0, 9, 19, 29, 39, 49],
              [1, 10, 20, 30, 40, 50])
ax.set_xlabel("Denoising step")
ax.set_title("Precision Scheduling Across 50 Steps")
ax.legend(handles=[
    Patch(color="#4682b4", label="FP16"),
    Patch(color="#ed9648", label="Selective FP8")
], loc="upper center", bbox_to_anchor=(.5, -.25),
   ncol=2, frameon=False)
save(fig, "02_precision_schedules")

# Figure 3: Latency
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.barh(names, lat, color=colors,
               xerr=std, capsize=3)
ax.invert_yaxis()
ax.bar_label(bars, fmt="%.3f s", padding=7)
ax.set_xlim(0, max(lat)*1.18)
ax.set_xlabel("Mean generation latency (s)")
ax.set_title("Inference Latency on NVIDIA H200")
ax.grid(axis="x", alpha=.2)
save(fig, "03_latency_comparison")

# Figure 4: GenEval category heatmap
categories = [
    "single_object", "two_object", "counting",
    "colors", "position", "color_attr"
]

files = ["fp16", "fp8", "ours_15",
         "ours_30", "qdiffusion"]

scores = np.zeros((len(categories), len(files)))

for j, method in enumerate(files):
    text = Path(
        f"results/geneval_scores/{method}_summary.txt"
    ).read_text()

    for i, category in enumerate(categories):
        match = re.search(
            rf"^\s*{category}\s*=\s*([\d.]+)%",
            text, re.MULTILINE
        )
        assert match, (method, category)
        scores[i, j] = float(match.group(1))

scores = np.vstack([scores, acc])

fig, ax = plt.subplots(figsize=(8, 5))
im = ax.imshow(scores, cmap="YlGn",
               vmin=0, vmax=100, aspect="auto")

ax.set_xticks(range(5), names, rotation=15)
ax.set_yticks(range(7), [
    "Single object", "Two objects", "Counting",
    "Colors", "Position", "Color attribution",
    "Overall"
])

for i in range(scores.shape[0]):
    for j in range(scores.shape[1]):
        v = scores[i, j]
        ax.text(j, i, f"{v:.1f}%",
                ha="center", va="center",
                color="white" if v > 75 else "black")

fig.colorbar(im, ax=ax, label="Accuracy (%)")
ax.set_title("GenEval Semantic Accuracy")
save(fig, "04_geneval_heatmap")

# Figure 5: Latency-accuracy trade-off
fig, ax = plt.subplots(figsize=(8, 4.8))

offsets = [(-12, -20), (12, 12),
           (-25, 25), (0, -25), (-95, 12)]

for i, name in enumerate(names):
    ax.scatter(lat[i], acc[i], s=100,
               color=colors[i], zorder=3)
    ax.annotate(name, (lat[i], acc[i]),
                xytext=offsets[i],
                textcoords="offset points",
                fontsize=10,
                arrowprops=dict(
                    arrowstyle="-",
                    color=colors[i], lw=.8
                ))

ax.set_xscale("log")
ax.set_xlim(.43, 7)
ax.set_ylim(29, 46)
ax.set_xlabel("Generation latency (s, log scale)")
ax.set_ylabel("GenEval accuracy (%)")
ax.set_title("Latency–Semantic Accuracy Trade-off")
ax.grid(alpha=.2)
save(fig, "05_latency_accuracy_tradeoff")

print("\nALL FINAL FIGURES GENERATED")
