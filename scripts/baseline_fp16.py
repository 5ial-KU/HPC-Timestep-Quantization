import torch
import time
import csv
import statistics
from pathlib import Path
from diffusers import StableDiffusionPipeline, DDIMScheduler
from huggingface_hub import model_info

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
REVISION = model_info(MODEL_ID).sha

OUTPUT = Path("results/baseline")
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

    image.save(OUTPUT / "images" / f"fp16_{i+1}.png")

    results.append({
        "precision": "FP16",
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

with open(OUTPUT / "fp16_metrics.csv", "w") as f:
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

