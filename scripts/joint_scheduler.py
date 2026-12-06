import csv
import json
import itertools
from pathlib import Path

out = Path("results/joint_scheduler")
out.mkdir(parents=True, exist_ok=True)

gamma = 2.9629450806775424
margin = 38.0

candidates = []

for bucket in (40, 80, 120, 160):

    root = Path(
        f"results/kernel_buckets/bucket_{bucket}"
    )

    with (root / "summary.csv").open() as f:
        rows = {
            r["method"]: r
            for r in csv.DictReader(f)
        }

    policy = json.loads(
        (root / "bucket_policy.json").read_text()
    )

    macs = policy["fp8_macs_per_step"]

    base = float(rows["FP16"]["mean_latency_ms"])

    delta = (
        float(rows["FP8"]["mean_latency_ms"]) - base
    ) / 50

    errors = [
        float(rows[f"steps_{i:02d}_{i+4:02d}"]["mean_MSE"])
        for i in range(1, 50, 5)
    ]

    for bits in itertools.product((0, 1), repeat=10):

        k = 5 * sum(bits)

        switches = sum(
            a != b for a, b in zip(bits, bits[1:])
        )

        mse = sum(
            b * e for b, e in zip(bits, errors)
        )

        if k == 50:
            mse = float(rows["FP8"]["mean_MSE"])

        latency = base + k * delta + switches * gamma

        candidates.append(dict(
            bucket=bucket,
            bits="".join(map(str, bits)),
            fp8_steps=k,
            switches=switches,
            fp8_macs=k * macs,
            predicted_mse=mse,
            predicted_ms=latency,
            guarded_ms=latency + margin
        ))

results = []

for budget in (600, 650, 700, 750):

    feasible = [
        r for r in candidates
        if r["guarded_ms"] <= budget
    ]

    for method, pool in [
        (
            "fixed_160_quality",
            [r for r in feasible if r["bucket"] == 160]
        ),
        (
            "fixed_160_transition",
            [r for r in feasible
             if r["bucket"] == 160
             and r["switches"] <= 1]
        ),
        (
            "ours_joint",
            [r for r in feasible
             if r["switches"] <= 1]
        )
    ]:

        if not pool:
            print(budget, method, "INFEASIBLE")
            continue

        best = min(pool, key=lambda r: (
            -r["fp8_macs"],
            r["predicted_mse"],
            r["predicted_ms"]
        ))

        results.append(dict(
            budget_ms=budget,
            method=method,
            **best
        ))

def save(name, rows):
    with (out / name).open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        w.writeheader()
        w.writerows(rows)

save("candidates.csv", candidates)
save("selected_schedules.csv", results)

print("\nFINAL JOINT SCHEDULER RESULTS")

for r in results:
    print(
        r["budget_ms"], r["method"],
        "Bucket:", r["bucket"],
        "FP8 steps:", r["fp8_steps"],
        "Switches:", r["switches"],
        "FP8 TMACs:", round(r["fp8_macs"]/1e12, 3),
        "Latency:", round(r["predicted_ms"], 2),
        "Guarded:", round(r["guarded_ms"], 2),
        "MSE:", round(r["predicted_mse"], 7),
        "Schedule:", r["bits"]
    )

print("Candidates:", len(candidates))
print("COMPLETED SUCCESSFULLY")
