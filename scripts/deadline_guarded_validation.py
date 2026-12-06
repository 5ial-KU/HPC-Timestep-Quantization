import ast
import csv
import time
import random
import statistics
from pathlib import Path

import torch
from torch._dynamo.utils import counters

out = Path("results/deadline_guarded_validation")
out.mkdir(parents=True, exist_ok=True)

# Load our existing shared-weight execution paths.
path = Path("scripts/shared_scheduler.py")

src = path.read_text().replace(
    "results/shared_scheduler",
    "results/deadline_guarded_validation"
)

tree = ast.parse(src)

node = next(
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name == "make_schedule"
)

prefix = "\n".join(src.splitlines()[:node.end_lineno])

ns = {"__name__": "__main__", "__file__": str(path)}
exec(compile(prefix, str(path), "exec"), ns)

generate = ns["generate"]
make_schedule = ns["make_schedule"]

budgets = [555, 575, 595, 615, 635, 655]

with open("results/latency_budget_guarded/budget_sweep.csv") as f:
    selected = [
        r for r in csv.DictReader(f)
        if int(r["budget_ms"]) in budgets
    ]

patterns = sorted({
    r["bits"] for r in selected
} | {"0000000000", "1111111111"})

def expand(bits):
    schedule = make_schedule(*[
        (i * 5 + 1, i * 5 + 5)
        for i, b in enumerate(bits)
        if b == "1"
    ])

    assert list(schedule) == [
        "FP8" if b == "1" else "FP16"
        for b in bits for _ in range(5)
    ]

    return schedule

schedules = {b: expand(b) for b in patterns}

cases = [
    ("A green sports car on a mountain road", 9101),
    ("A lighthouse overlooking a stormy ocean", 9102),
    ("A small robot carrying a blue suitcase", 9103)
]

def timed(prompt, seed, schedule):
    torch.cuda.synchronize()

    before = counters["stats"]["unique_graphs"]

    start = time.perf_counter()
    generate(prompt, seed, schedule)
    torch.cuda.synchronize()

    ms = (time.perf_counter() - start) * 1000

    graphs = counters["stats"]["unique_graphs"] - before

    return ms, graphs

print("\nWARMUP")

for bits in patterns:
    for _ in range(2):
        timed(*cases[0], schedules[bits])

print("\nMEASURED EXPERIMENT")

rows = []
rng = random.Random(2026)

for prompt, seed in cases:
    for repeat in range(5):

        order = patterns.copy()
        rng.shuffle(order)

        for bits in order:

            ms, graphs = timed(
                prompt, seed, schedules[bits]
            )

            row = dict(
                bits=bits,
                prompt=prompt,
                seed=seed,
                repeat=repeat,
                fp8_steps=bits.count("1") * 5,
                switches=sum(
                    a != b
                    for a, b in zip(bits, bits[1:])
                ),
                latency_ms=ms,
                new_graphs=graphs
            )

            rows.append(row)

            print(
                seed, repeat, bits,
                round(ms, 3), "ms",
                flush=True
            )

def save_csv(name, data):
    with (out / name).open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(data[0])
        )
        writer.writeheader()
        writer.writerows(data)

save_csv("metrics.csv", rows)

summary = []

for r in selected:

    budget = int(r["budget_ms"])

    values = [
        x["latency_ms"] for x in rows
        if x["bits"] == r["bits"]
    ]

    mean = statistics.mean(values)

    summary.append(dict(
        budget_ms=budget,
        method=r["method"],
        bits=r["bits"],
        fp8_steps=r["fp8_steps"],
        switches=r["switches"],
        predicted_ms=r["predicted_latency_ms"],
        actual_mean_ms=mean,
        std_ms=statistics.stdev(values),
        p95_ms=statistics.quantiles(
            values, n=100, method="inclusive"
        )[94],
        prediction_error_ms=(
            mean - float(r["predicted_latency_ms"])
        ),
        deadline_success_pct=100 * sum(
            v <= budget for v in values
        ) / len(values),
        samples=len(values)
    ))

save_csv("summary.csv", summary)

print("\nFINAL DEADLINE RESULTS")

for r in summary:
    print(
        r["budget_ms"],
        r["method"],
        "FP8:", r["fp8_steps"],
        "Predicted:", round(float(r["predicted_ms"]), 2),
        "Actual:", round(r["actual_mean_ms"], 2),
        "Deadline success:",
        round(r["deadline_success_pct"], 2),
        "%"
    )

print("\nREFERENCE LATENCIES")

for bits in ("0000000000", "1111111111"):
    values = [
        r["latency_ms"] for r in rows
        if r["bits"] == bits
    ]

    print(bits, statistics.mean(values), "ms")

print("Measured generations:", len(rows))

print(
    "New graphs:",
    sum(r["new_graphs"] for r in rows)
)

print("\nCOMPLETED SUCCESSFULLY")
