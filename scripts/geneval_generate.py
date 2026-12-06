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

OUT = Path("results/geneval_subset")
OUT.mkdir(parents=True, exist_ok=True)

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"

STEPS = 50
WINDOW = 5
REPEATS = 3



CASES = [
    ("A golden retriever sitting in a garden", 701),
    ("A medieval castle surrounded by mountains", 702),
    ("A green train crossing a stone bridge", 703),
    ("A glass of orange juice beside a red apple", 704),
    ("A futuristic drone flying above a desert", 705),
    ("A small boat on a river at sunrise", 706)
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




import random
from collections import defaultdict

metadata_path = Path(
    "data/external/geneval/prompts/"
    "evaluation_metadata.jsonl"
)

metadata = [
    json.loads(line)
    for line in metadata_path.read_text().splitlines()
    if line.strip()
]

groups = defaultdict(list)

for index, item in enumerate(metadata):
    groups[item["tag"]].append((index, item))

assert len(groups) == 6

rng = random.Random(2026)

selected = []

for tag in sorted(groups):
    selected.extend(rng.sample(groups[tag], 5))

assert len(selected) == 30

SEEDS = [42, 123, 456, 789]

schedules = {
    "fp16": ["FP16"] * 50,
    "fp8": ["FP8"] * 50,
    "ours_15": ["FP16"] * 35 + ["FP8"] * 15,
    "ours_30": ["FP16"] * 20 + ["FP8"] * 30
}

manifest = {
    "sampling_seed": 2026,
    "generation_seeds": SEEDS,
    "schedules": schedules,
    "prompts": [
        {"original_index": index, **item}
        for index, item in selected
    ]
}

(OUT / "manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

print("Warming up both precision paths...")

for name in ["fp16", "fp8"]:
    generate(
        selected[0][1]["prompt"],
        SEEDS[0],
        schedules[name]
    )

    torch.cuda.synchronize()

print("Warm-up completed.")

records = []

for index, item in selected:

    print("Prompt:", index, item["prompt"])

    for method, schedule in schedules.items():

        folder = OUT / method / f"{index:05d}"
        samples = folder / "samples"

        samples.mkdir(parents=True, exist_ok=True)

        (folder / "metadata.jsonl").write_text(
            json.dumps(item)
        )

        for sample_id, seed in enumerate(SEEDS):

            destination = samples / f"{sample_id:05d}.png"

            # Resume safely if interrupted.
            if destination.exists():
                continue

            torch.cuda.synchronize()
            start = time.perf_counter()

            image = generate(
                item["prompt"],
                seed,
                schedule
            )

            torch.cuda.synchronize()

            latency = time.perf_counter() - start

            image.save(destination)

            records.append({
                "prompt_index": index,
                "category": item["tag"],
                "method": method,
                "seed": seed,
                "latency_s": latency
            })

            with open(OUT / "generation_metrics.csv", "a") as f:

                writer = csv.DictWriter(
                    f, fieldnames=records[-1].keys()
                )

                if f.tell() == 0:
                    writer.writeheader()

                writer.writerow(records[-1])

        print(method, "completed", flush=True)

print("GenEval image generation completed.")
print("Results saved to:", OUT)
