import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time
import csv
import gc
import statistics
from pathlib import Path
from diffusers import StableDiffusionPipeline, DDIMScheduler

OUT = Path("results/native_int8")
OUT.mkdir(parents=True, exist_ok=True)

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
PROMPT = "A small wooden cabin beside a mountain lake, realistic photography"

assert torch.cuda.is_available()

def quantize(x):
    x = x.float()
    scale = (x.abs().amax(dim=-1, keepdim=True)
             / 127).clamp_min(1e-8)

    q = (x / scale).round().clamp(-127, 127)
    return q.to(torch.int8), scale


class NativeINT8Linear(nn.Module):

    def __init__(self, layer):
        super().__init__()

        q, scale = quantize(layer.weight.detach())

        self.register_buffer("weight_int8",
                             q.t().contiguous())
        self.register_buffer("weight_scale",
                             scale.reshape(1, -1))
        self.register_buffer(
            "bias",
            None if layer.bias is None
            else layer.bias.detach().clone()
        )

    def forward(self, x):
        shape = x.shape

        q, scale = quantize(
            x.reshape(-1, shape[-1])
        )

        # Pad small or unaligned matrix dimensions.
        rows = q.shape[0]
        padded = max(32, ((rows + 7) // 8) * 8)

        if padded > rows:
            q = F.pad(q, (0, 0, 0, padded - rows))

        # Real integer matrix multiplication.
        acc = torch._int_mm(
            q.contiguous(), self.weight_int8
        )

        # Rescale only after integer computation.
        y = acc[:rows].float()
        y = y * scale * self.weight_scale

        if self.bias is not None:
            y = y + self.bias.float()

        return y.to(x.dtype).reshape(
            *shape[:-1], y.shape[-1]
        )


print("Loading Stable Diffusion...")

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


rows = []

def benchmark(name):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    resident = torch.cuda.memory_allocated() / 1024**3

    print("\nBenchmarking:", name)
    print("Resident GPU memory:", resident, "GiB")

    for _ in range(3):
        generate()

    times = []
    peaks = []

    for i in range(10):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()
        image = generate()
        torch.cuda.synchronize()

        latency = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 1024**3

        times.append(latency)
        peaks.append(peak)

        rows.append({
            "method": name,
            "run": i + 1,
            "latency_s": latency,
            "resident_gib": resident,
            "peak_gib": peak
        })

        if i == 0:
            image.save(OUT / f"{name}.png")

    print("Mean latency:", statistics.mean(times))
    print("Median latency:", statistics.median(times))
    print("Mean peak VRAM:", statistics.mean(peaks))

    return image


# Rebenchmark FP16 under identical conditions.
reference = benchmark("fp16")

# Replace eligible U-Net linear layers.
count = 0
skipped = []

names = [
    name for name, layer in pipe.unet.named_modules()
    if isinstance(layer, nn.Linear)
]

for name in names:
    layer = pipe.unet.get_submodule(name)

    if layer.in_features % 8 or layer.out_features % 8:
        skipped.append(name)
        continue

    parent, _, child = name.rpartition(".")
    module = pipe.unet.get_submodule(parent)

    setattr(module, child, NativeINT8Linear(layer))
    count += 1

del layer
gc.collect()
torch.cuda.empty_cache()

print("\nNative INT8 layers:", count)
print("Skipped layers:", skipped)
assert count > 0

quantized = benchmark("native_int8")

with open(OUT / "metrics.csv", "w") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

# Compare numerical image deviation.
a = np.asarray(reference, dtype=np.float32) / 255
b = np.asarray(quantized, dtype=np.float32) / 255

mse = float(np.mean((a - b)**2))
mae = float(np.mean(np.abs(a - b)))
psnr = -10 * np.log10(mse) if mse > 0 else float("inf")

print("\n===== IMAGE COMPARISON =====")
print("MSE:", mse)
print("MAE:", mae)
print("PSNR:", psnr)

# Separate profiling run, excluded from benchmark timing.
from torch.profiler import profile, ProfilerActivity

with profile(
    activities=[
        ProfilerActivity.CPU,
        ProfilerActivity.CUDA
    ],
    record_shapes=True
) as prof:
    generate(steps=2)
    torch.cuda.synchronize()

prof.export_chrome_trace(str(OUT / "native_trace.json"))

for event in prof.key_averages():
    if "_int_mm" in event.key:
        print("Native operation:", event.key)
        print("Operation count:", event.count)

print("\nResults saved to:", OUT)
