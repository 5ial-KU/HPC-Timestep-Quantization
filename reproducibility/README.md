# How to repeat the experiments

## 1. Hardware and software

The experiments used one NVIDIA H200 (143,771 MiB) on Khalifa University's Madar cluster, driver 580.95.05, four CPU cores and 32 GB host memory.

| Environment | Purpose | Python | PyTorch | CUDA build |
|---|---|---|---|---|
| `hpc20` | Main quantization and scheduling | 3.11.18 | 2.8.0+cu128 | 12.8 |
| `qdiff` | Q-Diffusion baseline | 3.10.22 | 2.0.1+cu118 | 11.8 |
| `geneval` | Image evaluation | 3.10.22 | 2.0.1+cu118 | 11.8 |

To recreate the main environment:

```bash
conda create -n hpc20 --file reproducibility/hpc20_conda_explicit.txt
conda activate hpc20
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r reproducibility/hpc20_requirements.txt
```

For the other two environments, use their corresponding Conda and pip files and the PyTorch `cu118` index. The GenEval environment also uses MMCV built for CUDA 11.8 and PyTorch 2.0:

https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html

The files record the installed versions. A complete fresh installation has not been tested.

## 2. Model and data

The main model is `stable-diffusion-v1-5/stable-diffusion-v1-5`, revision `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`.

All main tests use DDIM, 50 denoising steps, 512 × 512 images, guidance scale 7.5 and batch size 1. Prompts and random seeds are matched between methods.

Download the official COCO 2017 annotations and extract them under `data/coco/`. The scripts use `data/coco/annotations/captions_val2017.json`. The selected captions and seeds are in `results/coco_calibration/calibration_manifest.json`.

## 3. External baselines

Place the original repositories under `data/external/` with these directory names. Check out the listed revisions.

| Directory | Revision |
|---|---|
| `q-diffusion` | `715783da70baa267321d6700ceb8941400c309d1` |
| `geneval` | `af4902f24d3ca90ebbb446dd9891a59e0f82725f` |
| `mmdetection` | `e9cae2d0787cd5c2fc6165a6061f92fa09e48fb1` |
| `taming-transformers` | `3ba01b241669f5ade541ce990f7650a3b8f65318` |

Required model files:

- `models/qdiffusion/sd_w8a8_ckpt.pth` (Q-Diffusion W8A8, Google Drive ID `1ufqDGmbDAm7ejmxkNEVc1In_ZRv9WfVw`).
- `models/qdiffusion/sd-v1-4.ckpt` ([Stable Diffusion 1.4](https://huggingface.co/CompVis/stable-diffusion-v-1-4-original)).
- `models/geneval/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth` (GenEval's Mask2Former model).

Model weights are not included. Download them from their original sources. The exact checkpoint and data checksums are in `reproducibility/artifact_versions.txt`.

## 4. Set up the project folder

Run commands from the repository root. Use a separate working copy when repeating GPU experiments so that the original CSV files are not overwritten.

```bash
export PROJECT="$PWD"
export HF_HOME="$PROJECT/cache/huggingface"
export TORCHINDUCTOR_CACHE_DIR="$PROJECT/cache/inductor"
export TRITON_CACHE_DIR="$PROJECT/cache/triton"
export TORCHINDUCTOR_COMPILE_THREADS=4
```

## 5. Recreate the final results without a GPU

```bash
python scripts/joint_scheduler.py
python scripts/joint_validation.py --summarize
python scripts/reproduce_joint_figure.py
```

These use the saved data. The expected results are 4,096 candidate schedules, 168 validation runs and 48/48 joint-method deadlines met. For all report tables and figures, run `Reproduce_Report.ipynb` as described in the main README.

## 6. Repeat the GPU experiments

Activate `hpc20` on a CUDA-capable GPU. Run the scripts in this order.

### Initial tests

```bash
python scripts/baseline_fp16.py
python scripts/simulated_int8.py
python scripts/native_int8.py
python scripts/optimized_int8.py
python scripts/optimized_int8_selective.py
python scripts/optimized_fp8.py
```

### Timestep selection and switching

```bash
python scripts/timestep_sensitivity.py
python scripts/combined_schedules.py
python scripts/automatic_scheduler.py
python scripts/shared_scheduler.py
python scripts/final_evaluation.py
python scripts/coco_calibration.py
python scripts/switching_overhead.py
python scripts/latency_budget_scheduler.py
python scripts/latency_budget_measured.py
python scripts/deadline_validation.py
python scripts/guarded_scheduler.py
python scripts/deadline_guarded_validation.py
```

### Layer selection and final validation

```bash
for n in 40 80 120 160; do
    python scripts/kernel_bucket_calibration.py --layers "$n"
done

python scripts/joint_scheduler.py

for n in 80 120 160; do
    python scripts/joint_validation.py --layers "$n"
done

python scripts/joint_validation.py --summarize
```

## 7. External evaluation

Generate the GenEval subset using the main environment and `scripts/geneval_generate.py`. Use the separate `qdiff` environment for the Q-Diffusion images:

```bash
export PYTHONPATH="$PROJECT/data/external/q-diffusion:$PROJECT/data/external/taming-transformers:${PYTHONPATH:-}"
python scripts/qdiffusion_benchmark.py
```

Use `geneval` for scoring. Set `CONFIG` to the matching Mask2Former configuration in the external MMDetection checkout, then run the wrapper for each method:

```bash
for method in fp16 fp8 ours_15 ours_30 qdiffusion; do
    python scripts/geneval_compatible.py \
        "$PROJECT/results/geneval_subset/$method" \
        --outfile "$PROJECT/results/geneval_scores/$method.jsonl" \
        --model-path "$PROJECT/models/geneval" \
        --model-config "$CONFIG"
done
```

The wrapper uses the PyTorch version of deformable attention because the original MMCV CUDA operation failed on the H200. The same evaluator was used for every method. Its equivalence was not independently checked.

## 8. Profiling and interpretation

Six compressed traces are in `profiling/`. For example:

```bash
gzip -dc profiling/fp8_compiled.json.gz > fp8_trace.json
```

Open the JSON in Perfetto. The SHA-256 checksums of the uncompressed traces are in `profiling/manifest.csv`.

MSE and PSNR compare each image with its matching FP16 reference. They do not measure absolute visual quality. Latency may change with GPU clocks, caches and software. The measured deadline success rate is not a guarantee for future inputs.
