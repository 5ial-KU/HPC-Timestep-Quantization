import torch
import time
import csv
import statistics
from pathlib import Path
from diffusers import StableDiffusionPipeline, DDIMScheduler
from huggingface_hub import model_info

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
REVISION = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"

OUTPUT = Path("results/simulated_int8")
(OUTPUT / "images").mkdir(parents=True, exist_ok=True)

PROMPT = "A small wooden cabin beside a mountain lake, realistic photography"
SEED = 42
STEPS = 50
RESOLUTION = 512
GUIDANCE = 7.5
REPEATS = 3

print("GPU:", torch.cuda.get_device_name(0))
print("Model:", MODEL_ID)
print("Revision:", REVISION)
print("Loading model...")

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    torch_dtype=torch.float16,
    variant="fp16",
    use_safetensors=True
).to("cuda")


# Simulated symmetric INT8 quantization.
# Linear layers only; computation remains FP16.

def fake_int8(x):
    xf = x.float()
    scale = (xf.abs().amax(
        dim=-1, keepdim=True
    ) / 127).clamp_min(1e-8)

    q = torch.round(xf / scale).clamp(-127, 127)
    return (q * scale).to(x.dtype)

def activation_hook(module, args):
    return (fake_int8(args[0]), *args[1:])

count = 0

with torch.no_grad():
    for name, layer in pipe.unet.named_modules():
        if isinstance(layer, torch.nn.Linear):
            layer.weight.copy_(fake_int8(layer.weight))
            layer.register_forward_pre_hook(activation_hook)
            count += 1

print("Simulated INT8 linear layers:", count)
assert count > 0


pipe.scheduler = DDIMScheduler.from_config(
    pipe.scheduler.config
)

@torch.inference_mode()
def generate():
    generator = torch.Generator(
        device="cuda"
    ).manual_seed(SEED)

    return pipe(
        PROMPT,
        height=RESOLUTION,
        width=RESOLUTION,
        num_inference_steps=STEPS,
        guidance_scale=GUIDANCE,
        generator=generator
    ).images[0]

print("Running warm-up...")
generate()
torch.cuda.synchronize()

results = []

for i in range(REPEATS):
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    start = time.perf_counter()
    image = generate()
    torch.cuda.synchronize()

    latency = time.perf_counter() - start
    memory = torch.cuda.max_memory_allocated() / 1024**3

    image.save(OUTPUT / "images" / f"sim_int8_{i+1}.png")

    results.append({
        "precision": "Simulated-W8A8",
        "model_revision": REVISION,
        "seed": SEED,
        "steps": STEPS,
        "resolution": RESOLUTION,
        "guidance_scale": GUIDANCE,
        "run": i + 1,
        "latency_s": latency,
        "peak_allocated_gib": memory
    })

    print(f"Run {i+1}: {latency:.3f}s | {memory:.3f} GiB")

with open(OUTPUT / "sim_int8_metrics.csv", "w") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\n===== BASELINE RESULTS =====")
print("Mean latency:", statistics.mean(
    r["latency_s"] for r in results
))
print("Mean peak GPU memory:", statistics.mean(
    r["peak_allocated_gib"] for r in results
))
print("Results saved to:", OUTPUT)

