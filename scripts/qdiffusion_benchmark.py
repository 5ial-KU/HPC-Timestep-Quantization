import os
import sys
import csv
import json
import shutil
from pathlib import Path

project = Path(os.environ["PROJECT"])
repo = project / "data/external/q-diffusion"
reference = project / "results/geneval_subset/fp16"
output = project / "results/geneval_subset/qdiffusion"
work = project / "results/qdiffusion"

output.mkdir(parents=True, exist_ok=True)
work.mkdir(parents=True, exist_ok=True)

seeds = [42, 123, 456, 789]
jobs = []

for folder in sorted(reference.iterdir()):
    if not (folder / "metadata.jsonl").is_file():
        continue

    metadata = json.loads(
        (folder / "metadata.jsonl").read_text().splitlines()[0]
    )

    dst = output / folder.name
    (dst / "samples").mkdir(parents=True, exist_ok=True)

    shutil.copy2(
        folder / "metadata.jsonl",
        dst / "metadata.jsonl"
    )

    for i, seed in enumerate(seeds):
        jobs.append({
            "prompt": metadata["prompt"],
            "seed": seed,
            "prompt_id": folder.name,
            "sample_id": i,
            "target": str(dst / "samples" / f"{i:05d}.png"),
            "warmup": False
        })

assert len(jobs) == 120, len(jobs)

warmups = [
    dict(jobs[0], warmup=True,
         target=str(work / f"warmup_{i}.png"))
    for i in range(3)
]

bench_jobs = warmups + jobs
bench_records = []

prompt_file = work / "prompts.txt"
prompt_file.write_text(
    "\n".join(j["prompt"] for j in bench_jobs) + "\n"
)

script = repo / "scripts/txt2img.py"
source = script.read_text()

def insert_after(anchor, lines):
    global source
    matches = [
        line for line in source.splitlines()
        if line.strip() == anchor
    ]
    assert len(matches) == 1, anchor
    line = matches[0]
    indent = line[:len(line) - len(line.lstrip())]
    if line.endswith(":"):
        indent += "    "
    replacement = line + "\n" + "\n".join(
        indent + item for item in lines
    )
    source = source.replace(line, replacement, 1)

insert_after(
    'for prompts in tqdm(data, desc="data"):',
    [
        'bench_job = bench_jobs[len(bench_records)]',
        'seed_everything(bench_job["seed"])',
        'torch.cuda.synchronize()',
        'torch.cuda.reset_peak_memory_stats()',
        'bench_start = time.perf_counter()'
    ]
)

insert_after(
    "x_samples_ddim = x_samples_ddim.cpu().permute(0, 2, 3, 1).numpy()",
    [
        'torch.cuda.synchronize()',
        'bench_elapsed = time.perf_counter() - bench_start',
        'bench_records.append(dict(bench_job, latency_s=bench_elapsed, peak_gib=torch.cuda.max_memory_allocated()/2**30))',
        'print("BENCHMARK:", len(bench_records), bench_elapsed, flush=True)'
    ]
)

anchor = 'img.save(os.path.join(sample_path, f"{base_count:05}.png"))'
assert source.count(anchor) == 1
source = source.replace(
    anchor,
    'img.save(bench_job["target"])'
)

os.chdir(repo)

sys.argv = [
    str(script),
    "--from-file", str(prompt_file),
    "--config", "configs/stable-diffusion/v1-inference.yaml",
    "--ckpt", str(project / "models/qdiffusion/sd-v1-4.ckpt"),
    "--cali_ckpt", str(project / "models/qdiffusion/sd_w8a8_ckpt.pth"),
    "--cond", "--ptq",
    "--weight_bit", "8",
    "--quant_mode", "qdiff",
    "--no_grad_ckpt", "--split", "--resume",
    "--quant_act", "--act_bit", "8",
    "--sm_abit", "16",
    "--n_samples", "1",
    "--n_iter", "1",
    "--ddim_steps", "50",
    "--ddim_eta", "0",
    "--H", "512",
    "--W", "512",
    "--scale", "7.5",
    "--seed", "42",
    "--skip_grid",
    "--outdir", str(work / "benchmark_raw")
]

exec(compile(source, str(script), "exec"), {
    "__name__": "__main__",
    "__file__": str(script),
    "bench_jobs": bench_jobs,
    "bench_records": bench_records
})

records = [r for r in bench_records if not r["warmup"]]
assert len(records) == 120
assert len(list(output.glob("*/samples/*.png"))) == 120

with (work / "generation_metrics.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

import statistics

latencies = [r["latency_s"] for r in records]

print("\nFINAL Q-DIFFUSION RESULTS")
print("Images:", len(records))
print("Mean latency:", statistics.mean(latencies))
print("Latency std:", statistics.stdev(latencies))
print("Mean peak GiB:", statistics.mean(
    r["peak_gib"] for r in records
))
print("BENCHMARK COMPLETE")
