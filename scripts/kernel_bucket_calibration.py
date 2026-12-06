import argparse
import ast
import csv
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch._dynamo.utils import counters

parser = argparse.ArgumentParser()
parser.add_argument(
    "--layers", type=int, required=True,
    choices=[40, 80, 120, 160]
)
args = parser.parse_args()
n = args.layers

out = Path(f"results/kernel_buckets/bucket_{n}")
out.mkdir(parents=True, exist_ok=True)

policy = json.loads(Path(
    "results/optimized_fp8/fp8_compiled/shape_policy.json"
).read_text())

threshold = {
    40: 8192, 80: 2048, 120: 512, 160: 128
}[n]

all_fp8 = {
    name for name, v in policy.items()
    if v["precision"] == "FP8"
}

selected = {
    name for name in all_fp8
    if min(policy[name]["rows"]) >= threshold
}

assert len(all_fp8) == 160
assert len(selected) == n

def macs(name):
    v = policy[name]
    assert len(v["rows"]) == 1
    return (
        v["rows"][0]
        * v["in_features"]
        * v["out_features"]
    )

(out / "bucket_policy.json").write_text(json.dumps({
    "fp8_layers": n,
    "min_rows": threshold,
    "selected_layers": sorted(selected),
    "fp8_macs_per_step": sum(
        macs(name) for name in selected
    ),
    "eligible_macs_per_step": sum(
        macs(name) for name in all_fp8
    )
}, indent=2))

# Reuse existing shared-weight implementation.
path = Path("scripts/shared_scheduler.py")
src = path.read_text()

src = src.replace(
    "results/shared_scheduler", str(out)
)

marker = "assert len(eligible) == 160"
assert src.count(marker) == 1

src = src.replace(
    marker,
    marker + "\n"
    "assert set(eligible) == BUCKET_ALL\n"
    "eligible = set(eligible) & BUCKET_SELECTED\n"
    "assert len(eligible) == BUCKET_N\n"
)

for marker in (
    "assert count == 160",
    "assert fp8_count == 160"
):
    assert src.count(marker) == 1
    src = src.replace(
        marker, marker.replace("160", "BUCKET_N")
    )

tree = ast.parse(src)

node = next(
    x for x in tree.body
    if isinstance(x, ast.FunctionDef)
    and x.name == "make_schedule"
)

ns = {
    "__name__": "__main__",
    "__file__": str(path),
    "BUCKET_ALL": all_fp8,
    "BUCKET_SELECTED": selected,
    "BUCKET_N": n
}

exec(compile(
    "\n".join(src.splitlines()[:node.end_lineno]),
    str(path), "exec"
), ns)

generate = ns["generate"]
make_schedule = ns["make_schedule"]

# Use four captions from the original COCO calibration set.
manifest = json.loads(Path(
    "results/coco_calibration/calibration_manifest.json"
).read_text())

cases = manifest["samples"][::5]
assert len(cases) == 4

(out / "calibration_cases.json").write_text(
    json.dumps(cases, indent=2)
)

schedules = {
    "FP16": make_schedule(),
    "FP8": make_schedule((1, 50))
}

for i in range(1, 50, 5):
    schedules[f"steps_{i:02d}_{i+4:02d}"] = (
        make_schedule((i, i+4))
    )

def timed(prompt, seed, schedule):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    before = counters["stats"]["unique_graphs"]

    start = time.perf_counter()
    img = generate(prompt, seed, schedule)
    torch.cuda.synchronize()

    ms = (time.perf_counter() - start) * 1000

    peak = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    graphs = (
        counters["stats"]["unique_graphs"] - before
    )

    return img, ms, peak, graphs

def save(name, rows):
    with (out / name).open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

print("WARMUP", n, flush=True)

warm = []

for method in ("FP16", "FP8", "steps_36_40"):
    for rep in range(3):

        _, ms, peak, graphs = timed(
            cases[0]["prompt"],
            cases[0]["seed"],
            schedules[method]
        )

        warm.append(dict(
            method=method,
            repeat=rep,
            latency_ms=ms,
            peak_gib=peak,
            new_graphs=graphs
        ))

        print(warm[-1], flush=True)

save("warmup.csv", warm)

rows = []
rng = random.Random(2026)

for c in cases:
    prompt, seed = c["prompt"], c["seed"]

    ref = np.asarray(
        generate(prompt, seed, schedules["FP16"]),
        dtype=np.float32
    ) / 255.0

    for repeat in range(2):

        order = list(schedules)
        rng.shuffle(order)

        for method in order:

            schedule = schedules[method]

            img, ms, peak, graphs = timed(
                prompt, seed, schedule
            )

            arr = np.asarray(
                img, dtype=np.float32
            ) / 255.0

            mse = float(np.mean((arr-ref)**2))

            psnr = (
                float(-10*np.log10(mse))
                if mse > 0 else float("inf")
            )

            rows.append(dict(
                bucket=n,
                method=method,
                prompt=prompt,
                seed=seed,
                repeat=repeat,
                fp8_steps=schedule.count("FP8"),
                switches=sum(
                    a != b for a, b in
                    zip(schedule, schedule[1:])
                ),
                latency_ms=ms,
                peak_gib=peak,
                MSE=mse,
                PSNR_dB=psnr,
                new_graphs=graphs
            ))

            print(
                n, seed, repeat, method,
                round(ms, 3), mse, graphs,
                flush=True
            )

    save("metrics.csv", rows)

summary = []

for method in schedules:

    r = [
        x for x in rows if x["method"] == method
    ]

    summary.append(dict(
        bucket=n,
        method=method,
        samples=len(r),
        fp8_steps=r[0]["fp8_steps"],
        switches=r[0]["switches"],
        mean_latency_ms=statistics.mean(
            x["latency_ms"] for x in r
        ),
        std_latency_ms=statistics.stdev(
            x["latency_ms"] for x in r
        ),
        mean_peak_gib=statistics.mean(
            x["peak_gib"] for x in r
        ),
        mean_MSE=statistics.mean(
            x["MSE"] for x in r
        ),
        mean_PSNR_dB=statistics.mean(
            x["PSNR_dB"] for x in r
        ),
        new_graphs=sum(
            x["new_graphs"] for x in r
        )
    ))

save("summary.csv", summary)

print("FINAL BUCKET RESULTS", n, flush=True)

for r in summary:
    print(r, flush=True)

print("Total measured generations:", len(rows))
print("COMPLETED SUCCESSFULLY")
