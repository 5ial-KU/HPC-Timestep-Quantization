import csv
import math
import json
from pathlib import Path

out = Path("results/latency_budget_guarded")
out.mkdir(parents=True, exist_ok=True)

def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))

root = Path("results/latency_budget_measured")

candidates = read(root / "candidates.csv")
original = read(root / "budget_sweep.csv")

measurements = read(
    "results/deadline_validation/metrics.csv"
)

predictions = {
    r["bits"]: float(r["predicted_latency_ms"])
    for r in candidates
}

residuals = [
    float(r["latency_ms"]) - predictions[r["bits"]]
    for r in measurements
]

margin = max(0, math.ceil(max(residuals)))

print("Calibrated safety margin:", margin, "ms")

budgets = [555, 575, 595, 615, 635, 655]

results = [
    r for r in original
    if int(r["budget_ms"]) in budgets
]

rejected = []

for budget in budgets:

    feasible = [
        r for r in candidates
        if int(r["switches"]) <= 1
        and float(r["predicted_latency_ms"])
        + margin <= budget
    ]

    if not feasible:
        rejected.append(budget)
        print(budget, "NO FEASIBLE SCHEDULE")
        continue

    best = min(
        feasible,
        key=lambda r: (
            -int(r["fp8_steps"]),
            float(r["predicted_mse"]),
            float(r["predicted_latency_ms"])
        )
    )

    results.append(dict(
        budget_ms=budget,
        method="ours_guarded",
        **best,
        feasible=True
    ))

    print(
        budget,
        "FP8 steps:", best["fp8_steps"],
        "Guarded latency:",
        round(
            float(best["predicted_latency_ms"])
            + margin, 3
        ),
        "Schedule:", best["bits"]
    )

with (out / "budget_sweep.csv").open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0])
    )
    writer.writeheader()
    writer.writerows(results)

(out / "margin.json").write_text(
    json.dumps(dict(
        margin_ms=margin,
        calibration_samples=len(measurements),
        rejected_budgets_ms=rejected
    ), indent=2)
)

print("COMPLETED SUCCESSFULLY")
