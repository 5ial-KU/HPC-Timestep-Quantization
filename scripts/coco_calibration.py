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

OUT = Path("results/coco_calibration")
OUT.mkdir(parents=True, exist_ok=True)

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"

STEPS = 50
WINDOW = 5
REPEATS = 3

CASES = [('A pizza that is sitting on a platter.', 1001), ('A man swinging a baseball bat during a baseball game.', 1002), ('An old train is pulled up to a passenger terminal.', 1003), ('A red sign letting drivers know to stop.', 1004), ('A cake with white icing, mint leaves and strawberries.', 1005), ('Hikers make it past a sign post in snowy conditions.', 1006), ('A polar bear and a bird near a small pond.', 1007), ('A horse laying down on top of a lush green field.', 1008), ('A man with a beard at sound board in front of microphone.', 1009), ('A man holding a baby taking a picture.', 1010), ('a white tent cover and many surfboards in a rack and people', 1011), ('A hot dog and a bun with some mustard.', 1012), ('The end of a carrot is shown after someone has been eating it.', 1013), ('A man in a wetsuit surfing a wave on a surf board.', 1014), ('A desk with a computer, computer keyboard, mug, empty plastic bottle, red pen, and a laptop.', 1015), ('Baby zebra sucking milk from its mothers teat.', 1016), ('A cat sleeping on the edge of a laptop computer.', 1017), ('The young skateboarder is riding on a cement driveway.', 1018), ('four brown and white giraffes eating greens together', 1019), ('A large, ornate clock tower rises above another skyscraper.', 1020)]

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


schedules = {
    "FP16": ["FP16"] * STEPS
}

for start in range(0, STEPS, WINDOW):

    schedule = ["FP16"] * STEPS

    schedule[start:start + WINDOW] = (
        ["FP8"] * WINDOW
    )

    name = f"steps_{start+1:02d}_{start+WINDOW:02d}"

    schedules[name] = schedule

schedules["FP8"] = ["FP8"] * STEPS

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

    for name, schedule in schedules.items():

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

# Sensitivity heatmap.
windows = summary[1:-1]

values = [r["mean_MSE"] for r in windows]

fig, ax = plt.subplots(figsize=(13, 2.8))

im = ax.imshow(
    [values],
    cmap="YlOrRd",
    aspect="auto"
)

ax.set_xticks(range(10))
ax.set_xticklabels([
    f"{i+1}-{i+5}"
    for i in range(0, 50, 5)
])

ax.set_yticks([])
ax.set_xlabel("Quantized denoising steps")
ax.set_title("FP8 timestep sensitivity")

for i, v in enumerate(values):
    ax.text(
        i, 0, f"{v:.4g}",
        ha="center", va="center",
        fontsize=9
    )

fig.colorbar(im, ax=ax, label="Mean MSE")

plt.tight_layout()

plt.savefig(
    OUT / "sensitivity_heatmap.png",
    dpi=200
)

plt.close()

# Image comparison for the original cabin prompt.
from PIL import Image

fig, axes = plt.subplots(
    3, 4, figsize=(14, 11)
)

for ax, name in zip(axes.flat, schedules):

    image = Image.open(
        OUT / "case_1" / f"{name}.png"
    )

    result = next(
        r for r in records
        if r["case"] == 1
        and r["method"] == name
    )

    ax.imshow(image)

    ax.set_title(
        f"{name}\n"
        f"PSNR: {result['PSNR_dB']:.2f} dB"
    )

    ax.axis("off")

fig.suptitle(
    "Timestep-conditioned FP8: image comparison",
    fontsize=17
)

plt.tight_layout()

plt.savefig(
    OUT / "quality_comparison.png",
    dpi=180
)

plt.close()

print("\nResults saved to:", OUT)
