import copy
import csv
import json
import time
import statistics
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from diffusers import StableDiffusionPipeline, DDIMScheduler

from torchao.quantization import (
    quantize_,
    Float8DynamicActivationFloat8WeightConfig
)

OUT = Path("results/final_evaluation")
OUT.mkdir(parents=True, exist_ok=True)

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"

STEPS = 50
WINDOW = 5
REPEATS = 3




CASES = [
    ("A tiger walking through a dense jungle", 801),
    ("A modern glass skyscraper at night", 802),
    ("A blue motorcycle on a mountain road", 803),
    ("A white yacht sailing across the ocean", 804),
    ("A bowl of strawberries on a white table", 805),
    ("A snowy village illuminated at Christmas", 806),
    ("An underwater robot exploring coral reefs", 807),
    ("A futuristic racing car on a circuit", 808),
    ("A lighthouse standing on a rocky coast", 809),
    ("A butterfly resting on a purple flower", 810),
    ("A traditional Japanese garden in spring", 811),
    ("A portrait of an elderly fisherman", 812),
    ("A yellow taxi on a rainy city street", 813),
    ("A small cabin in a snowy forest", 814),
    ("A silver airplane flying above clouds", 815),
    ("A camel walking across desert dunes", 816),
    ("A cat sitting beside an open window", 817),
    ("A green teapot and two white cups", 818),
    ("A waterfall surrounded by tropical trees", 819),
    ("An autonomous drone flying through a gate", 820)
]

print("Loading model...")

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL,
    revision=REVISION,
    torch_dtype=torch.float16,
    variant="fp16",
    use_safetensors=True,
    local_files_only=True
).to("cuda")

pipe.scheduler = DDIMScheduler.from_config(
    pipe.scheduler.config
)

pipe.set_progress_bar_config(disable=True)

# Preserve the original FP16 U-Net.
fp16 = pipe.unet.eval()

# Create an independent FP8 U-Net.
fp8 = copy.deepcopy(fp16).eval()

policy_path = Path(
    "results/optimized_fp8/fp8_compiled/shape_policy.json"
)

policy = json.loads(policy_path.read_text())

eligible = {
    name for name, info in policy.items()
    if info["precision"] == "FP8"
}

assert len(eligible) == 160

quantize_(
    fp8,
    Float8DynamicActivationFloat8WeightConfig(
        set_inductor_config=False,
        activation_dtype=torch.float8_e4m3fn,
        weight_dtype=torch.float8_e4m3fn,
        granularity=None,
        version=2
    ),
    filter_fn=lambda module, name: (
        isinstance(module, nn.Linear)
        and name in eligible
    )
)

count = sum(
    type(m.weight).__name__ == "Float8Tensor"
    for m in fp8.modules()
    if isinstance(m, nn.Linear)
)

assert count == 160

print("FP8 layers:", count)


# Share unchanged parameters between both U-Nets.
import gc

torch.cuda.synchronize()

memory_before = (
    torch.cuda.memory_allocated() / 1024**3
)

original = dict(fp16.named_parameters())

protected = {
    name + ".weight"
    for name in eligible
}

shared_count = 0
shared_bytes = 0

for name, parameter in list(fp8.named_parameters()):

    # Preserve the actual FP8 weights.
    if name in protected:
        continue

    if name not in original:
        continue

    reference = original[name]

    if type(parameter) is not type(reference):
        continue

    if parameter.shape != reference.shape:
        continue

    if parameter.dtype != reference.dtype:
        continue

    if not torch.equal(parameter, reference):
        continue

    parent, _, child = name.rpartition(".")

    module = (
        fp8.get_submodule(parent)
        if parent else fp8
    )

    setattr(module, child, reference)

    assert getattr(module, child) is reference

    shared_count += 1

    shared_bytes += (
        parameter.numel() * parameter.element_size()
    )

del parameter
gc.collect()
torch.cuda.empty_cache()
torch.cuda.synchronize()

memory_after = (
    torch.cuda.memory_allocated() / 1024**3
)

print("Shared parameters:", shared_count)

print("Shared parameter storage GiB:",
      shared_bytes / 1024**3)

print("Resident memory before:", memory_before)
print("Resident memory after:", memory_after)

print("Resident memory reduction:",
      memory_before - memory_after)

# Verify FP8 weights are still preserved.
fp8_count = sum(
    type(m.weight).__name__ == "Float8Tensor"
    for m in fp8.modules()
    if isinstance(m, nn.Linear)
)

assert fp8_count == 160

assert shared_count > 0

with open(OUT / "memory_sharing.json", "w") as f:
    json.dump({
        "shared_parameters": shared_count,
        "shared_storage_gib": shared_bytes / 1024**3,
        "resident_before_gib": memory_before,
        "resident_after_gib": memory_after,
        "fp8_layers": fp8_count
    }, f, indent=2)


models = {
    "FP16": torch.compile(
        fp16, mode="default", fullgraph=False
    ),
    "FP8": torch.compile(
        fp8, mode="default", fullgraph=False
    )
}


@torch.inference_mode()
def generate(prompt, seed, schedule):

    pipe.unet = models[schedule[0]]
    visited = []

    def callback(pipeline, i, t, kwargs):

        assert pipeline.unet is models[schedule[i]]
        visited.append(i)

        if i + 1 < STEPS:

            if schedule[i + 1] != schedule[i]:
                pipeline.unet = models[schedule[i + 1]]

        return kwargs

    result = pipe(
        prompt,
        height=512,
        width=512,
        num_inference_steps=STEPS,
        guidance_scale=7.5,
        generator=torch.Generator(
            device="cuda"
        ).manual_seed(seed),
        callback_on_step_end=callback
    ).images[0]

    assert visited == list(range(STEPS))

    return result



def make_schedule(*ranges):
    schedule = ["FP16"] * STEPS

    for first, last in ranges:
        schedule[first-1:last] = (
            ["FP8"] * (last-first+1)
        )

    return schedule


from itertools import product

# Read calibration measurements.
with open("results/timestep_sensitivity/summary.csv") as f:
    calibration = {
        r["method"]: r
        for r in csv.DictReader(f)
    }

base = float(
    calibration["FP16"]["mean_latency_s"]
)

uniform = float(
    calibration["FP8"]["mean_latency_s"]
)

delta = (uniform - base) / STEPS

errors = []
residuals = []

for i in range(10):

    name = f"steps_{i*5+1:02d}_{i*5+5:02d}"

    row = calibration[name]

    errors.append(float(row["mean_MSE"]))

    switches = 1 if i in [0, 9] else 2

    residuals.append(
        (
            float(row["mean_latency_s"])
            - base - 5 * delta
        ) / switches
    )

gamma = max(0, statistics.median(residuals))

print("Estimated FP8 cost per step:", delta)
print("Estimated transition cost:", gamma)

# Enumerate all possible window assignments.
candidates = []

for bits in product([0, 1], repeat=10):

    switches = sum(
        a != b
        for a, b in zip(bits, bits[1:])
    )

    fp8_steps = sum(bits) * 5

    predicted_error = sum(
        bit * error
        for bit, error in zip(bits, errors)
    )

    predicted_latency = (
        base
        + fp8_steps * delta
        + switches * gamma
    )

    candidates.append({
        "bits": bits,
        "fp8_steps": fp8_steps,
        "switches": switches,
        "predicted_MSE": predicted_error,
        "predicted_latency_s": predicted_latency
    })

with open(OUT / "candidates.csv", "w") as f:
    writer = csv.DictWriter(
        f, fieldnames=candidates[0].keys()
    )
    writer.writeheader()
    writer.writerows(candidates)

def expand(candidate):

    return [
        "FP8" if bit else "FP16"
        for bit in candidate["bits"]
        for _ in range(5)
    ]

schedules = {
    "FP16": ["FP16"] * STEPS,
    "FP8": ["FP8"] * STEPS
}

selected = {}

for budget in [15, 30]:

    pool = [
        c for c in candidates
        if c["fp8_steps"] == budget
    ]

    # Quality-only optimization.
    quality = min(
        pool,
        key=lambda c: c["predicted_MSE"]
    )

    # Transition-constrained latency-aware policy.
    feasible = [
        c for c in pool
        if c["switches"] <= 1
    ]

    latency_aware = min(
        feasible,
        key=lambda c: (
            c["predicted_MSE"],
            c["predicted_latency_s"]
        )
    )

    selected[f"quality_{budget}"] = quality
    selected[f"latency_aware_{budget}"] = latency_aware

for name, candidate in selected.items():

    schedules[name] = expand(candidate)

    print(name, candidate)


# Equal-budget early quantization controls.
schedules["early_15"] = ["FP8"] * 15 + ["FP16"] * 35
schedules["early_30"] = ["FP8"] * 30 + ["FP16"] * 20

with open(OUT / "selected_schedules.json", "w") as f:
    json.dump({
        "fp16_latency_s": base,
        "fp8_delta_per_step_s": delta,
        "estimated_switch_cost_s": gamma,
        "selected": selected
    }, f, indent=2)

(OUT / "schedules.json").write_text(
    json.dumps(schedules, indent=2)
)

# Warm up both compiled execution paths.
print("Compiling and warming up FP16 and FP8...")

for name in ["FP16", "FP8"]:
    generate(*CASES[0], schedules[name])

    torch.cuda.synchronize()

    print(name, "warm-up completed")

records = []

for case_id, (prompt, seed) in enumerate(CASES):

    print("\nCase:", case_id + 1)
    print("Prompt:", prompt)

    folder = OUT / f"case_{case_id+1}"
    folder.mkdir(exist_ok=True)

    reference = None

    import random
    names = [n for n in schedules if n != "FP16"]
    random.Random(seed).shuffle(names)

    for name in ["FP16"] + names:
        schedule = schedules[name]

        times = []
        peaks = []

        for repeat in range(REPEATS):

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            start = time.perf_counter()

            image = generate(prompt, seed, schedule)

            torch.cuda.synchronize()

            times.append(time.perf_counter() - start)

            peaks.append(
                torch.cuda.max_memory_allocated()
                / 1024**3
            )

            if repeat == 0:

                image.save(folder / f"{name}.png")

                test = np.asarray(
                    image.convert("RGB"),
                    dtype=np.float32
                ) / 255.0

        if reference is None:
            reference = test.copy()

        diff = np.abs(reference - test)

        mse = float(np.mean(diff**2))
        mae = float(np.mean(diff))

        psnr = (
            float(-10 * np.log10(mse))
            if mse > 0 else float("inf")
        )

        switches = sum(
            a != b
            for a, b in zip(schedule, schedule[1:])
        )

        row = {
            "case": case_id + 1,
            "prompt": prompt,
            "seed": seed,
            "method": name,
            "fp8_steps": schedule.count("FP8"),
            "switches": switches,
            "latency_s": statistics.mean(times),
            "individual_latencies_s": times,
            "peak_gib": statistics.mean(peaks),
            "MSE": mse,
            "MAE": mae,
            "PSNR_dB": psnr
        }

        records.append(row)

        print(
            f"{name:16s} | "
            f"{row['latency_s']:.4f}s | "
            f"PSNR {psnr:.2f} dB | "
            f"{row['peak_gib']:.3f} GiB"
        )

        # Save incremental results.
        with open(OUT / "metrics.csv", "w") as f:

            writer = csv.DictWriter(
                f, fieldnames=records[0].keys()
            )

            writer.writeheader()
            writer.writerows(records)

# Aggregate across the three prompt-seed pairs.
summary = []

for name in schedules:

    group = [
        r for r in records
        if r["method"] == name
    ]

    summary.append({
        "method": name,
        "mean_latency_s": statistics.mean(
            r["latency_s"] for r in group
        ),
        "mean_peak_gib": statistics.mean(
            r["peak_gib"] for r in group
        ),
        "mean_MSE": statistics.mean(
            r["MSE"] for r in group
        ),
        "mean_PSNR_dB": statistics.mean(
            r["PSNR_dB"] for r in group
        )
    })

with open(OUT / "summary.csv", "w") as f:

    writer = csv.DictWriter(
        f, fieldnames=summary[0].keys()
    )

    writer.writeheader()
    writer.writerows(summary)


from PIL import Image

names = list(schedules)

# Precision schedule visualization.
from matplotlib.colors import ListedColormap

matrix = [
    [int(p == "FP8") for p in schedules[name]]
    for name in names
]

fig, ax = plt.subplots(figsize=(14, 5))

ax.imshow(
    matrix,
    aspect="auto",
    interpolation="nearest",
    cmap=ListedColormap(["#3b82f6", "#9272cb"]),
    vmin=0,
    vmax=1
)

ax.set_yticks(range(len(names)), names)
ax.set_xticks(
    [0, 9, 19, 29, 39, 49],
    [1, 10, 20, 30, 40, 50]
)

ax.set_xlabel("Denoising step")
ax.set_title("FP16 / FP8 precision schedules")

plt.tight_layout()
plt.savefig(OUT / "precision_schedules.png", dpi=200)
plt.close()

# Quality and latency comparison.
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

latencies = [r["mean_latency_s"] for r in summary]

axes[0].barh(names, latencies, color="#3b82f6")
axes[0].invert_yaxis()
axes[0].set_xlabel("Latency (seconds)")
axes[0].set_title("Inference latency")

errors = [r["mean_MSE"] for r in summary]

axes[1].barh(names, errors, color="#9272cb")
axes[1].invert_yaxis()
axes[1].set_xlabel("Mean MSE against FP16")
axes[1].set_title("Image deviation")

plt.tight_layout()
plt.savefig(OUT / "performance_comparison.png", dpi=200)
plt.close()

# Image comparison for each evaluation prompt.
for case_id in [1, 7, 12, 20]:

    fig, axes = plt.subplots(
        2, 4, figsize=(15, 8)
    )

    for ax, name in zip(axes.flat, names):

        image = Image.open(
            OUT / f"case_{case_id}" / f"{name}.png"
        )

        row = next(
            r for r in records
            if r["case"] == case_id
            and r["method"] == name
        )

        ax.imshow(image)
        ax.set_title(
            f"{name} | {row['PSNR_dB']:.2f} dB"
        )
        ax.axis("off")

    for ax in axes.flat[len(names):]:
        ax.axis("off")
    fig.suptitle(CASES[case_id-1][0])

    plt.tight_layout()

    plt.savefig(
        OUT / f"comparison_case_{case_id}.png",
        dpi=170
    )

    plt.close()

print("Combined schedule results saved to:", OUT)
