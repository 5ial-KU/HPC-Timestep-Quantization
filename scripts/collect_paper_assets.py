import json
import shutil
from pathlib import Path

out = Path("paper_assets")
out.mkdir(exist_ok=True)

def collect(src):
    src = Path(src)
    if not src.is_file():
        print("Missing:", src)
        return
    dst = out / src
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)

# Collect figures and experimental summaries
experiments = [
    "baseline",
    "quality",
    "quality_native",
    "quality_all",
    "native_int8",
    "optimized",
    "optimized_selective",
    "optimized_fp8",
    "timestep_sensitivity",
    "combined_schedules",
    "automatic_scheduler",
    "shared_scheduler",
    "final_evaluation",
    "coco_calibration",
    "geneval_scores",
    "final_figures"
]

extensions = {
    ".png", ".svg", ".pdf", ".csv",
    ".json", ".jsonl", ".txt"
}

for name in experiments:
    folder = Path("results") / name

    for p in sorted(folder.glob("*")):
        if p.is_file() and p.suffix in extensions:
            if "trace" not in p.name:
                collect(p)

# Collect representative raw generated images
for case in [1, 7, 12, 20]:
    folder = Path(
        f"results/final_evaluation/case_{case}"
    )
    for p in folder.glob("*.png"):
        collect(p)

# Compiler and GPU profiling results
for name in [
    "optimized",
    "optimized_selective",
    "optimized_fp8"
]:
    for p in (Path("results") / name).rglob("*"):
        if p.is_file() and p.name in [
            "summary.json",
            "metrics.csv",
            "profiler_summary.txt",
            "shape_policy.json",
            "image.png"
        ]:
            collect(p)

# GenEval: select the first prompt in each category
root = Path("results/geneval_subset")
reference = root / "fp16"

methods = [
    "fp16", "fp8", "ours_15",
    "ours_30", "qdiffusion"
]

selected = {}

for folder in sorted(reference.iterdir()):
    meta = folder / "metadata.jsonl"
    if not meta.is_file():
        continue

    m = json.loads(meta.read_text().splitlines()[0])
    tag = m["tag"]

    if tag not in selected:
        selected[tag] = {
            "folder": folder.name,
            "prompt": m["prompt"]
        }

assert len(selected) == 6, selected

# Two matching seeds per category and method
for tag, info in selected.items():
    for method in methods:
        folder = root / method / info["folder"]

        collect(folder / "metadata.jsonl")

        for sample in ["00000.png", "00001.png"]:
            p = folder / "samples" / sample
            assert p.is_file(), p
            collect(p)

(out / "selected_geneval_prompts.json").write_text(
    json.dumps(selected, indent=2)
)

# Reproducibility information
for name in [
    "results/geneval_subset/manifest.json",
    "results/geneval_subset/generation_metrics.csv",
    "results/qdiffusion/generation_metrics.csv",
    "results/external_baseline_provenance.txt",
    "README.md"
]:
    collect(name)

files = [p for p in out.rglob("*") if p.is_file()]

print("\nPAPER ASSETS READY")
print("Files:", len(files))
print("Images:", len(list(out.rglob("*.png"))))
print("Size (MiB):",
      round(sum(p.stat().st_size for p in files)/2**20, 2))

print("\nSelected GenEval prompts:")
for tag, info in selected.items():
    print(tag, ":", info["prompt"])
