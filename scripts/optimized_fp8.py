import torch
import torch.nn as nn
import torchao
import numpy as np
import time
import csv
import json
import gc
import statistics
import argparse
from collections import Counter
from pathlib import Path

from diffusers import (
    StableDiffusionPipeline,
    DDIMScheduler
)

from torchao.quantization import (
    quantize_,
    Float8DynamicActivationFloat8WeightConfig
)

parser = argparse.ArgumentParser()

parser.add_argument("mode", choices=[
    "fp16_eager",
    "fp8_eager",
    "fp16_compiled",
    "fp8_compiled"
])

MODE = parser.parse_args().mode

OUT = Path("results/optimized_fp8") / MODE
OUT.mkdir(parents=True, exist_ok=True)

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"

PROMPT = (
    "A small wooden cabin beside a mountain lake, "
    "realistic photography"
)

assert torch.cuda.is_available()

print("Method:", MODE)
print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("TorchAO:", torchao.__version__)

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

# Apply quantization when requested.
if MODE.startswith("fp8"):


    # Discover actual linear input dimensions.
    shapes = {}
    handles = []

    def make_hook(name):
        def hook(module, args):
            x = args[0]
            m = x.numel() // x.shape[-1]
            shapes.setdefault(name, set()).add(int(m))
        return hook

    for name, layer in pipe.unet.named_modules():
        if isinstance(layer, nn.Linear):
            handles.append(
                layer.register_forward_pre_hook(
                    make_hook(name)
                )
            )

    print("Profiling linear layer shapes...")

    with torch.inference_mode():
        pipe(
            PROMPT,
            height=512,
            width=512,
            num_inference_steps=50,
            guidance_scale=7.5,
            generator=torch.Generator(
                device="cuda"
            ).manual_seed(42)
        )

    for handle in handles:
        handle.remove()

    eligible = set()
    policy = {}

    for name, layer in pipe.unet.named_modules():

        if not isinstance(layer, nn.Linear):
            continue

        rows = sorted(shapes.get(name, set()))

        supported = (
            bool(rows)
            and min(rows) > 16
            and layer.in_features % 16 == 0
            and layer.out_features % 16 == 0
        )

        if supported:
            eligible.add(name)

        policy[name] = {
            "rows": rows,
            "in_features": layer.in_features,
            "out_features": layer.out_features,
            "precision": "FP8" if supported else "FP16"
        }

    print("FP8 eligible layers:", len(eligible))
    print("FP16 retained layers:",
          len(policy) - len(eligible))

    for name, item in policy.items():
        if item["precision"] == "FP16":
            print("Keeping FP16:", name, item["rows"])

    with open(OUT / "shape_policy.json", "w") as f:
        json.dump(policy, f, indent=2)

    assert len(eligible) > 0


    print("Applying TorchAO FP8 quantization...")

    quantize_(
        pipe.unet,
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

weight_types = Counter(
    type(m.weight).__name__
    for m in pipe.unet.modules()
    if isinstance(m, nn.Linear)
)

print("Linear weight types:", weight_types)

if MODE.startswith("fp8"):
    assert weight_types.get(
        "Float8Tensor", 0
    ) > 0, "No quantized linear weights detected"

# Compile only the U-Net.
if MODE.endswith("compiled"):

    print("Enabling torch.compile...")

    pipe.unet = torch.compile(
        pipe.unet,
        mode="default",
        fullgraph=False
    )

@torch.inference_mode()
def generate(steps=50):

    return pipe(
        PROMPT,
        height=512,
        width=512,
        num_inference_steps=steps,
        guidance_scale=7.5,
        generator=torch.Generator(
            device="cuda"
        ).manual_seed(42)
    ).images[0]

gc.collect()
torch.cuda.empty_cache()
torch.cuda.synchronize()

resident = torch.cuda.memory_allocated() / 1024**3

# First request, including lazy compilation.
print("Running first generation...")

start = time.perf_counter()
generate()
torch.cuda.synchronize()

first_request = time.perf_counter() - start

print("First request latency:", first_request)

# Warm-up.
for _ in range(3):
    generate()

torch.cuda.synchronize()

rows = []

# Steady-state benchmark.
for i in range(10):

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    image = generate()

    torch.cuda.synchronize()

    latency = time.perf_counter() - start

    peak = torch.cuda.max_memory_allocated() / 1024**3

    if i == 0:
        image.save(OUT / "image.png")

    rows.append({
        "method": MODE,
        "run": i + 1,
        "latency_s": latency,
        "peak_gib": peak
    })

    print(
        f"Run {i+1}: "
        f"{latency:.4f}s | {peak:.4f} GiB"
    )

with open(OUT / "metrics.csv", "w") as f:
    writer = csv.DictWriter(
        f, fieldnames=rows[0].keys()
    )
    writer.writeheader()
    writer.writerows(rows)

times = [r["latency_s"] for r in rows]

summary = {
    "method": MODE,
    "gpu": torch.cuda.get_device_name(0),
    "model_revision": REVISION,
    "seed": 42,
    "steps": 50,
    "resolution": 512,
    "guidance_scale": 7.5,
    "weight_types": dict(weight_types),
    "first_request_s": first_request,
    "mean_latency_s": statistics.mean(times),
    "median_latency_s": statistics.median(times),
    "std_latency_s": statistics.stdev(times),
    "resident_before_first_request_gib": resident,
    "mean_peak_gib": statistics.mean(
        r["peak_gib"] for r in rows
    ),
    "images_per_second": 1 / statistics.mean(times)
}

with open(OUT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n===== BENCHMARK RESULTS =====")
print(json.dumps(summary, indent=2))

# Profile separately from measured latency.
from torch.profiler import profile, ProfilerActivity

with profile(
    activities=[
        ProfilerActivity.CPU,
        ProfilerActivity.CUDA
    ]
) as prof:
    generate(steps=2)
    torch.cuda.synchronize()

prof.export_chrome_trace(
    str(OUT / "trace.json")
)

table = prof.key_averages().table(
    sort_by="self_cuda_time_total",
    row_limit=25
)

print(table)

(OUT / "profiler_summary.txt").write_text(table)

print("Results saved to:", OUT)
