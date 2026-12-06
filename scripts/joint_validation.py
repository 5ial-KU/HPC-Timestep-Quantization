import ast
import csv
import sys
import random
import statistics
from pathlib import Path

root = Path("results/joint_validation")
root.mkdir(parents=True, exist_ok=True)

def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))

def save(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        w.writeheader()
        w.writerows(rows)

plan = read(
    "results/joint_scheduler/selected_schedules.csv"
)

candidates = read(
    "results/joint_scheduler/candidates.csv"
)

# Add workload-matched controls.
for r in list(plan):

    if r["method"] != "ours_joint":
        continue

    target = int(r["fp8_macs"])

    pool = [
        c for c in candidates
        if int(c["bucket"]) == 160
        and int(c["switches"]) <= 1
        and int(c["fp8_macs"]) >= target
    ]

    best = min(pool, key=lambda c: (
        int(c["fp8_macs"]),
        float(c["predicted_mse"]),
        float(c["predicted_ms"])
    ))

    plan.append(dict(
        budget_ms=r["budget_ms"],
        method="fixed_160_matched_work",
        **best
    ))

save(root / "evaluation_plan.csv", plan)

# Summarize after all GPU experiments.
if "--summarize" in sys.argv:

    measurements = []

    for bucket in sorted({
        int(r["bucket"]) for r in plan
    }):
        measurements.extend(read(
            root / f"bucket_{bucket}" / "metrics.csv"
        ))

    summary = []

    for r in plan:

        samples = [
            x for x in measurements
            if x["bucket"] == r["bucket"]
            and x["bits"] == r["bits"]
        ]

        latencies = [
            float(x["latency_ms"])
            for x in samples
        ]

        budget = float(r["budget_ms"])

        summary.append(dict(
            **r,
            samples=len(samples),
            actual_mean_ms=statistics.mean(latencies),
            actual_std_ms=statistics.stdev(latencies),
            actual_p95_ms=statistics.quantiles(
                latencies, n=100,
                method="inclusive"
            )[94],
            deadline_success_pct=100*sum(
                v <= budget for v in latencies
            )/len(latencies),
            actual_MSE=statistics.mean(
                float(x["MSE"]) for x in samples
            ),
            actual_PSNR_dB=statistics.mean(
                float(x["PSNR_dB"]) for x in samples
            ),
            peak_gib=max(
                float(x["peak_gib"]) for x in samples
            ),
            new_graphs=sum(
                int(x["new_graphs"]) for x in samples
            )
        ))

    save(root / "summary.csv", summary)

    print("\nFINAL JOINT VALIDATION")

    for r in summary:
        print(
            r["budget_ms"], r["method"],
            "Bucket:", r["bucket"],
            "Steps:", r["fp8_steps"],
            "Latency:", round(r["actual_mean_ms"], 2),
            "PSNR:", round(r["actual_PSNR_dB"], 2),
            "MSE:", round(r["actual_MSE"], 7),
            "Deadline:", round(
                r["deadline_success_pct"], 2
            ),
            "Memory:", round(r["peak_gib"], 3)
        )

    print("Measured generations:", len(measurements))
    print("COMPLETED SUCCESSFULLY")
    sys.exit(0)

# Reuse the working kernel calibration implementation.
path = Path("scripts/kernel_bucket_calibration.py")

src = path.read_text().replace(
    "results/kernel_buckets/bucket_{n}",
    "results/joint_validation/bucket_{n}"
)

tree = ast.parse(src)

node = next(
    x for x in tree.body
    if isinstance(x, ast.FunctionDef)
    and x.name == "save"
)

ns = {
    "__name__": "__main__",
    "__file__": str(path)
}

exec(compile(
    "\n".join(src.splitlines()[:node.end_lineno]),
    str(path), "exec"
), ns)

import numpy as np

bucket = ns["n"]
generate = ns["generate"]
timed = ns["timed"]
make_schedule = ns["make_schedule"]

out = root / f"bucket_{bucket}"
out.mkdir(parents=True, exist_ok=True)

patterns = sorted({
    r["bits"] for r in plan
    if int(r["bucket"]) == bucket
} | {"0000000000"})

schedules = {
    bits: make_schedule(*[
        (i*5+1, i*5+5)
        for i,b in enumerate(bits)
        if b == "1"
    ])
    for bits in patterns
}

cases = [
    ("A white sailboat near a tropical island", 9201),
    ("A red bicycle beside a brick wall", 9202),
    ("A robotic submarine beneath an iceberg", 9203),
    ("Two ceramic cups on a wooden table", 9204)
]

print("WARMUP", bucket, flush=True)

for bits in patterns:
    for _ in range(2):
        timed(*cases[0], schedules[bits])

rows = []
rng = random.Random(2026)

for prompt, seed in cases:

    reference = generate(
        prompt, seed, schedules["0000000000"]
    )

    ref = np.asarray(
        reference, dtype=np.float32
    ) / 255.0

    if seed == 9201:
        reference.save(out / "reference.png")

    for repeat in range(3):

        order = patterns.copy()
        rng.shuffle(order)

        for bits in order:

            img, ms, peak, graphs = timed(
                prompt, seed, schedules[bits]
            )

            arr = np.asarray(
                img, dtype=np.float32
            ) / 255.0

            mse = float(np.mean((arr-ref)**2))

            psnr = (
                float(-10*np.log10(mse))
                if mse > 0 else float("inf")
            )

            if seed == 9201 and repeat == 0:
                img.save(out / f"schedule_{bits}.png")

            rows.append(dict(
                bucket=bucket,
                bits=bits,
                prompt=prompt,
                seed=seed,
                repeat=repeat,
                fp8_steps=bits.count("1")*5,
                latency_ms=ms,
                peak_gib=peak,
                MSE=mse,
                PSNR_dB=psnr,
                new_graphs=graphs
            ))

            print(
                bucket, seed, repeat, bits,
                round(ms, 3), mse, graphs,
                flush=True
            )

    save(out / "metrics.csv", rows)

print("COMPLETED BUCKET", bucket)
print("Measured generations:", len(rows))
