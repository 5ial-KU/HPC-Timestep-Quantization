import ast
import csv
import time
import random
import statistics
from pathlib import Path

out = Path("results/switching_overhead")
out.mkdir(parents=True, exist_ok=True)

# Reuse the existing shared-weight implementation.
path = Path("scripts/shared_scheduler.py")

src = path.read_text().replace(
    "results/shared_scheduler",
    "results/switching_overhead"
)

tree = ast.parse(src)

node = next(
    n for n in tree.body
    if isinstance(n, ast.FunctionDef)
    and n.name == "make_schedule"
)

prefix = "\n".join(
    src.splitlines()[:node.end_lineno]
)

ns = {"__name__": "__main__", "__file__": str(path)}
exec(compile(prefix, str(path), "exec"), ns)

generate = ns["generate"]
make_schedule = ns["make_schedule"]

import torch

from torch._dynamo.utils import counters

def expand(bits):
    ranges = [
        (i * 5 + 1, i * 5 + 5)
        for i, bit in enumerate(bits)
        if bit == "1"
    ]

    schedule = make_schedule(*ranges)

    expected = [
        "FP8" if b == "1" else "FP16"
        for b in bits for _ in range(5)
    ]

    assert list(schedule) == expected, (
        "Unexpected schedule format", schedule
    )

    return schedule

patterns = {
    "switch_1": "0000011111",
    "switch_3": "0011100011",
    "switch_5": "0011001011",
    "switch_9": "0101010101"
}

methods = {}

for name, bits in patterns.items():
    methods[name + "_A"] = bits
    methods[name + "_B"] = "".join(
        "1" if b == "0" else "0"
        for b in bits
    )

schedules = {
    name: expand(bits)
    for name, bits in methods.items()
}

cases = [
    ("A tiger walking through a dense jungle", 801),
    ("An underwater robot exploring coral reefs", 807),
    ("An autonomous drone flying through a gate", 820)
]

def timed(prompt, seed, schedule):
    torch.cuda.synchronize()

    before = counters["stats"]["unique_graphs"]

    start = time.perf_counter()

    generate(prompt, seed, schedule)

    torch.cuda.synchronize()

    elapsed = (time.perf_counter() - start) * 1000

    after = counters["stats"]["unique_graphs"]

    return elapsed, after - before

prompt, seed = cases[0]

print("\nFIRST REQUEST AND GRAPH REUSE")

graph_rows = []

for precision, bits in [
    ("FP16", "0000000000"),
    ("FP8", "1111111111")
]:
    schedule = expand(bits)

    for run in range(4):
        ms, graphs = timed(prompt, seed, schedule)

        row = dict(
            precision=precision,
            run=run,
            latency_ms=ms,
            new_graphs=graphs
        )

        graph_rows.append(row)
        print(row, flush=True)

print("\nWARMING MIXED SCHEDULES")

for name, schedule in schedules.items():
    timed(prompt, seed, schedule)
    timed(prompt, seed, schedule)

print("\nBENCHMARKING")

rows = []
rng = random.Random(2026)

for prompt, seed in cases:
    for repeat in range(8):

        order = list(methods)
        rng.shuffle(order)

        for name in order:

            bits = methods[name]

            switches = sum(
                a != b for a, b in zip(bits, bits[1:])
            )

            ms, graphs = timed(
                prompt, seed, schedules[name]
            )

            rows.append(dict(
                method=name,
                bits=bits,
                seed=seed,
                repeat=repeat,
                fp8_steps=bits.count("1") * 5,
                switches=switches,
                latency_ms=ms,
                new_graphs=graphs
            ))

            print(
                seed, repeat, name,
                round(ms, 3),
                "ms | new graphs:", graphs,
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
save_csv("graph_reuse.csv", graph_rows)

summary = []

for n in (1, 3, 5, 9):

    values = [
        r["latency_ms"] for r in rows
        if r["switches"] == n
    ]

    summary.append(dict(
        switches=n,
        fp8_steps=25,
        samples=len(values),
        mean_latency_ms=statistics.mean(values),
        std_latency_ms=statistics.stdev(values)
    ))

save_csv("summary.csv", summary)

print("\nFINAL SWITCHING RESULTS")

for row in summary:
    print(row)

# Paired estimates: same prompt, seed and repeat.
slopes = []

for _, seed in cases:
    for repeat in range(8):
        pair = {}

        for n in (1, 9):
            pair[n] = statistics.mean(
                r["latency_ms"] for r in rows
                if r["switches"] == n
                and r["seed"] == seed
                and r["repeat"] == repeat
            )

        slopes.append((pair[9] - pair[1]) / 8)

print(
    "\nControlled extra latency per switch:",
    statistics.mean(slopes), "ms"
)

print(
    "Paired estimate standard deviation:",
    statistics.stdev(slopes), "ms"
)

print("Total measured generations:", len(rows))

print(
    "New graphs during measurement:",
    sum(r["new_graphs"] for r in rows)
)

print("\nCOMPLETED SUCCESSFULLY")
