import numpy as np
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt
import json

output = Path("results/quality_all")
output.mkdir(parents=True, exist_ok=True)

fp16 = Image.open(
    "results/baseline/images/fp16_1.png"
).convert("RGB")

sim = Image.open(
    "results/simulated_int8/images/sim_int8_1.png"
).convert("RGB")

native = Image.open(
    "results/native_int8/native_int8.png"
).convert("RGB")

a = np.asarray(fp16, dtype=np.float32) / 255.0
b = np.asarray(sim, dtype=np.float32) / 255.0
c = np.asarray(native, dtype=np.float32) / 255.0

assert a.shape == b.shape == c.shape

diff_sim = np.abs(a - b)
diff_native = np.abs(a - c)

def get_metrics(ref, test):
    mse = float(np.mean((ref - test) ** 2))
    mae = float(np.mean(np.abs(ref - test)))
    psnr = float(-10 * np.log10(mse)) if mse > 0 else float("inf")
    return {
        "MSE": mse,
        "MAE": mae,
        "PSNR_dB": psnr if mse > 0 else None
    }

metrics = {
    "simulated_int8": get_metrics(a, b),
    "native_int8": get_metrics(a, c)
}

print("Simulated INT8:")
for k, v in metrics["simulated_int8"].items():
    print(f"  {k}: {v}")

print("\nNative INT8:")
for k, v in metrics["native_int8"].items():
    print(f"  {k}: {v}")

with open(output / "quality_metrics_all.json", "w") as f:
    json.dump(metrics, f, indent=4)

fig, axes = plt.subplots(1, 5, figsize=(24, 5))

axes[0].imshow(fp16)
axes[0].set_title("FP16 Reference", fontsize=15)

axes[1].imshow(sim)
axes[1].set_title("Simulated W8A8", fontsize=15)

axes[2].imshow(native)
axes[2].set_title("Native INT8", fontsize=15)

axes[3].imshow(np.clip(diff_sim * 5, 0, 1))
axes[3].set_title("Simulated Diff x5", fontsize=15)

axes[4].imshow(np.clip(diff_native * 5, 0, 1))
axes[4].set_title("Native Diff x5", fontsize=15)

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig(
    output / "quality_comparison_all.png",
    dpi=250,
    bbox_inches="tight"
)

print("\nResults saved to:", output)
