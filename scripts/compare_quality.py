import numpy as np
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt
import json

output = Path("results/quality")
output.mkdir(parents=True, exist_ok=True)

fp16 = Image.open(
    "results/baseline/images/fp16_1.png"
).convert("RGB")

int8 = Image.open(
    "results/simulated_int8/images/sim_int8_1.png"
).convert("RGB")

a = np.asarray(fp16, dtype=np.float32) / 255
b = np.asarray(int8, dtype=np.float32) / 255

assert a.shape == b.shape

diff = np.abs(a - b)

mse = float(np.mean((a - b)**2))
mae = float(np.mean(diff))
psnr = float(-10 * np.log10(mse)) if mse > 0 else float("inf")

metrics = {
    "MSE": mse,
    "MAE": mae,
    "PSNR_dB": psnr if mse > 0 else None
}

for key, value in metrics.items():
    print(f"{key}: {value}")

with open(output / "quality_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(fp16)
axes[0].set_title("FP16 Reference")

axes[1].imshow(int8)
axes[1].set_title("Simulated W8A8")

axes[2].imshow(np.clip(diff * 5, 0, 1))
axes[2].set_title("Absolute Difference x5")

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig(
    output / "quality_comparison.png",
    dpi=250,
    bbox_inches="tight"
)

print("Results saved to:", output)
