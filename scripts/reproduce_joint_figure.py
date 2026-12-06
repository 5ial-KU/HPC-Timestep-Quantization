from pathlib import Path
import csv
import math
import statistics as stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
folder = ROOT / "results/joint_validation"

def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

summary = read(folder / "summary.csv")

raw = [
    r
    for p in sorted(folder.glob("bucket_*/metrics.csv"))
    for r in read(p)
]

assert len(raw) == 168
assert sum(int(r["new_graphs"]) for r in raw) == 0

for r in summary:

    samples = [
        a for a in raw
        if a["bucket"] == r["bucket"]
        and a["bits"] == r["bits"]
    ]

    assert len(samples) == int(r["samples"]) == 12

    latency = [
        float(a["latency_ms"]) for a in samples
    ]

    assert math.isclose(
        stats.mean(latency),
        float(r["actual_mean_ms"]),
        abs_tol=1e-6
    )

    assert math.isclose(
        stats.mean(float(a["MSE"]) for a in samples),
        float(r["actual_MSE"]),
        abs_tol=1e-10
    )

    assert math.isclose(
        100 * sum(
            t <= float(r["budget_ms"]) for t in latency
        ) / len(latency),
        float(r["deadline_success_pct"]),
        abs_tol=1e-6
    )

def series(method):
    return sorted(
        (r for r in summary if r["method"] == method),
        key=lambda r: int(r["budget_ms"])
    )

q = series("fixed_160_transition")
n = series("ours_joint")
m = series("fixed_160_matched_work")

budgets = [int(r["budget_ms"]) for r in n]

assert budgets == [600, 650, 700, 750]
assert all(
    float(r["deadline_success_pct"]) == 100 for r in n
)
assert sum(int(r["samples"]) for r in n) == 48

assert len(read(
    ROOT / "results/joint_scheduler/candidates.csv"
)) == 4096

x = list(range(4))
w = 0.35

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 350
})

fig, axs = plt.subplots(
    2, 1,
    figsize=(3.35, 2.75),
    gridspec_kw={"hspace": 0.55}
)

ax = axs[0]

ax.bar(
    [i-w/2 for i in x],
    [int(r["fp8_macs"])/1e12 for r in q],
    w, color="#4775a3", label="Fixed-160"
)

ax.bar(
    [i+w/2 for i in x],
    [int(r["fp8_macs"])/1e12 for r in n],
    w, color="#d47736", label="Joint"
)

ax.set_ylabel("FP8 TMACs")
ax.set_xticks(x, budgets)
ax.legend(frameon=False, fontsize=6.6, loc="upper left")
ax.set_title("(a) Coverage at equal deadline", fontsize=8)
ax.grid(axis="y", alpha=0.2)

ax = axs[1]

ax.plot(
    x, [float(r["actual_mean_ms"]) for r in n],
    "o-", color="#d47736", label="Joint"
)

ax.plot(
    x, [float(r["actual_mean_ms"]) for r in m],
    "s--", color="#4775a3", label="Workload control"
)

ax.plot(
    x, budgets, ":",
    color="#666666", label="Deadline"
)

ax.set_ylabel("Latency (ms)")
ax.set_xticks(x, budgets)
ax.set_xlabel("Deadline (ms)")
ax.set_title("(b) Measured latency", fontsize=8)
ax.legend(frameon=False, fontsize=6.3, loc="upper left")
ax.grid(axis="y", alpha=0.2)

out = ROOT / "results/final_figures"
out.mkdir(parents=True, exist_ok=True)

for ext in ("png", "svg"):
    fig.savefig(
        out / f"06_joint_tradeoff.{ext}",
        bbox_inches="tight",
        pad_inches=0.04
    )

plt.close(fig)

print("PASS: 4096 candidates")
print("PASS: 168 measured generations")
print("PASS: 48/48 joint deadlines")
print("PASS: Zero new graphs")
print("Figure: results/final_figures/06_joint_tradeoff.png")
