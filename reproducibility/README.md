# Reproducibility Guide

## 1. Hardware

Experiments were conducted on an NVIDIA H200 GPU
using the Madar HPC cluster at Khalifa University.

- GPU memory: 143771 MiB
- NVIDIA driver: 580.95.05
- CPU allocation: 4 cores
- Host memory allocation: 32 GB

## 2. Software environments

Three isolated Python environments were used.

| Environment | Python | PyTorch | CUDA |
|---|---|---|---|
| hpc20 | 3.11.18 | 2.8.0+cu128 | 12.8 |
| qdiff | 3.10.22 | 2.0.1+cu118 | 11.8 |
| geneval | 3.10.22 | 2.0.1+cu118 | 11.8 |

The accompanying files contain exact Conda package
specifications and installed Python package versions.

Example reconstruction of the main environment:

    conda create -n hpc20 \
        --file reproducibility/hpc20_conda_explicit.txt

    conda activate hpc20

    python -m pip install \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        -r reproducibility/hpc20_requirements.txt

For qdiff and geneval, use their corresponding
specification files and the PyTorch cu118 package index.

GenEval additionally requires the compatible MMCV build:

    https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html

These are reconstruction instructions based on the
recorded environments. Installation from scratch has
not been independently retested.

## 3. Model and dataset preparation

Main model:

    stable-diffusion-v1-5/stable-diffusion-v1-5

Revision:

    451f4fe16113bff5a5d2269ed5ad43b0592e9a14

Generation configuration:

- DDIM sampler
- 50 denoising steps
- 512 x 512 resolution
- Guidance scale 7.5
- Matched prompts and random seeds

COCO calibration requires:

    data/coco/annotations/captions_val2017.json

Download the official COCO 2017 annotations archive
and extract it under data/coco/.

The sampled captions and seeds are recorded in:

    results/coco_calibration/calibration_manifest.json

## 4. External research baselines

The following repositories must be restored under
data/external/ at their recorded Git revisions.

- Q-Diffusion
- GenEval
- MMDetection
- Taming Transformers

Exact revisions and checkpoint checksums are recorded in:

    results/external_baseline_provenance.txt

Required checkpoints:

    models/qdiffusion/sd_w8a8_ckpt.pth
    models/qdiffusion/sd-v1-4.ckpt
    models/geneval/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth

Q-Diffusion W8A8 checkpoint Google Drive ID:

    1ufqDGmbDAm7ejmxkNEVc1In_ZRv9WfVw

Stable Diffusion 1.4 checkpoint:

    https://huggingface.co/CompVis/stable-diffusion-v-1-4-original

Model weights are not redistributed in this repository.
Obtain them from their original sources and verify
the recorded checksums before use.

## 5. Runtime configuration

Run from the repository root.

    export PROJECT="$PWD"
    export HF_HOME="$PROJECT/cache/huggingface"
    export TORCHINDUCTOR_CACHE_DIR="$PROJECT/cache/inductor"
    export TRITON_CACHE_DIR="$PROJECT/cache/triton"
    export TORCHINDUCTOR_COMPILE_THREADS=4

## 6. Reproduce the final scheduler without a GPU

    python scripts/joint_scheduler.py
    python scripts/joint_validation.py --summarize

These commands reconstruct the optimization decisions
and summarize previously measured experimental results.

Expected candidate count: 4096.

Expected independent validation measurements: 168.

Expected joint-scheduler deadline successes: 48/48.

## 7. Reproduce GPU experiments

Activate the hpc20 environment.

    python scripts/baseline_fp16.py
    python scripts/simulated_int8.py
    python scripts/native_int8.py
    python scripts/optimized_int8.py
    python scripts/optimized_int8_selective.py
    python scripts/optimized_fp8.py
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

Joint kernel-bucket calibration:

    for n in 40 80 120 160; do
        python scripts/kernel_bucket_calibration.py --layers "$n"
    done

Joint scheduler:

    python scripts/joint_scheduler.py

Independent validation:

    for n in 80 120 160; do
        python scripts/joint_validation.py --layers "$n"
    done

    python scripts/joint_validation.py --summarize

Use a separate working copy to rerun experiments
without overwriting the original measurements.

## 8. External baseline evaluation

The Q-Diffusion benchmark uses the qdiff environment.

    export PYTHONPATH="$PROJECT/data/external/q-diffusion:$PROJECT/data/external/taming-transformers:$PYTHONPATH"

    python scripts/qdiffusion_benchmark.py

The GenEval compatibility wrapper uses the geneval
environment and replaces the unsupported MMCV
deformable attention operation with its PyTorch fallback.

The identical evaluator was applied to all methods.

## 9. Profiling

Six original PyTorch profiler traces are stored
as lossless gzip archives in profiling/.

Extract an example:

    gzip -dc profiling/fp8_compiled.json.gz > fp8_trace.json

Open the resulting JSON in Perfetto.

Verify decompressed trace checksums against:

    profiling/manifest.csv

## 10. Interpretation

Exact latency values may vary with GPU clocks,
compilation caches and runtime conditions.

PSNR and MSE measure numerical fidelity relative
to matched FP16 outputs, not absolute visual quality.

The joint optimizer maximizes estimated FP8 MAC
coverage subject to a guarded latency constraint.

Observed deadline compliance is empirical,
not a universal guarantee.
