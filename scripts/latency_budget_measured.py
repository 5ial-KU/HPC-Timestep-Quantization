import csv
import itertools
import json
import statistics
from pathlib import Path

source = Path("results/coco_calibration/summary.csv")
out = Path("results/latency_budget_measured")
out.mkdir(parents=True, exist_ok=True)

with source.open() as f:
    rows = {r["method"]: r for r in csv.DictReader(f)}

base = float(rows["FP16"]["mean_latency_s"])

delta = (
    float(rows["FP8"]["mean_latency_s"]) - base
) / 50

windows = [
    f"steps_{i:02d}_{i+4:02d}"
    for i in range(1, 50, 5)
]

errors = [
    float(rows[w]["mean_MSE"])
    for w in windows
]

gamma = statistics.median(
    (
        float(rows[w]["mean_latency_s"])
        - base - 5 * delta
    ) / (1 if i in (0, 9) else 2)
    for i, w in enumerate(windows)
)

gamma = 0.002962945080677542

candidates = []

for bits in itertools.product((0, 1), repeat=10):

    k = 5 * sum(bits)

    s = sum(
        a != b for a, b in zip(bits, bits[1:])
    )

    candidates.append(dict(
        bits="".join(map(str, bits)),
        fp8_steps=k,
        switches=s,
        predicted_mse=sum(
            b * e for b, e in zip(bits, errors)
        ),
        predicted_latency_ms=1000 * (
            base + k * delta + s * gamma
        )
    ))

results = []

for budget in range(530, 731):

    feasible = [
        c for c in candidates
        if c["predicted_latency_ms"] <= budget
    ]

    if not feasible:
        continue

    key = lambda c: (
        -c["fp8_steps"],
        c["predicted_mse"],
        c["predicted_latency_ms"]
    )

    ours = min(
        (c for c in feasible if c["switches"] <= 1),
        key=key
    )

    unrestricted = min(feasible, key=key)

    quality = min(
        (
            c for c in candidates
            if c["fp8_steps"] == ours["fp8_steps"]
        ),
        key=lambda c: (
            c["predicted_mse"], c["switches"]
        )
    )

    for method, c in [
        ("quality_only", quality),
        ("budget_unrestricted", unrestricted),
        ("ours", ours)
    ]:
        results.append(dict(
            budget_ms=budget,
            method=method,
            **c,
            feasible=c["predicted_latency_ms"] <= budget
        ))

for name, data in [
    ("candidates.csv", candidates),
    ("budget_sweep.csv", results)
]:
    with (out / name).open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(data[0])
        )
        writer.writeheader()
        writer.writerows(data)

(out / "cost_model.json").write_text(
    json.dumps(dict(
        fp16_ms=base * 1000,
        fp8_extra_per_step_ms=delta * 1000,
        estimated_switch_ms=gamma * 1000,
        window_mse=errors,
        max_switches=1
    ), indent=2)
)

print((out / "cost_model.json").read_text())

print("\nLATENCY BUDGET RESULTS")

for r in results:
    if r["budget_ms"] in (
        555, 575, 595, 615, 635, 655
    ):
        print(
            r["budget_ms"],
            r["method"],
            r["fp8_steps"],
            r["switches"],
            round(r["predicted_latency_ms"], 3),
            r["feasible"],
            r["bits"]
        )

print("\nCOMPLETED SUCCESSFULLY")
