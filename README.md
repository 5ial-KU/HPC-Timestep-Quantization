# Latency-Aware Timestep-Conditioned Quantization
## for Diffusion Models

COSC 738 - High Performance Computing
Khalifa University | Fall 2026

## Overview

This project investigates timestep-conditioned
quantization of diffusion models, considering
image quality, inference latency, GPU memory,
precision-switching overhead, and execution
graph reuse.

## Experimental Environment

- GPU: NVIDIA H200
- Python: 3.11.18
- PyTorch: 2.8.0
- CUDA runtime: 12.8
- Diffusers: 0.35.1
- TorchAO: 0.13.0
- Model: Stable Diffusion 1.5
- Scheduler: DDIM
- Resolution: 512 x 512
- Denoising steps: 50

## Preliminary Results

| Method | Latency (s) | Peak VRAM (GiB) | PSNR (dB) |
|---|---:|---:|---:|
| FP16 | 0.7744 | 3.2035 | Reference |
| Simulated INT8 | 1.3632 | 3.2035 | 23.01 |
| Native INT8 | 1.8741 | 2.9546 | 22.85 |

Native INT8 reduced peak allocated GPU memory
by approximately 7.77%, but increased latency.

These are preliminary single-prompt experiments.
FP16 and native INT8 use ten measured runs;
simulated INT8 uses three measured runs.

## Research Progress

- [x] HPC environment setup
- [x] FP16 inference baseline
- [x] Simulated W8A8 quantization
- [x] Preliminary image quality analysis
- [x] Native INT8 correctness verification
- [x] Native INT8 deployment
- [ ] Optimized native quantization
- [ ] Q-Diffusion baseline
- [ ] Timestep sensitivity analysis
- [ ] Quality-only precision scheduling
- [ ] Proposed latency-aware scheduling
- [ ] COCO and GenEval evaluation
- [ ] Ablation studies
- [ ] Final research paper

## Running the Experiments

Run from the repository root in a compatible
CUDA-enabled Python environment.

    python scripts/baseline_fp16.py
    python scripts/simulated_int8.py
    python scripts/compare_quality.py
    python scripts/native_int8.py

The native INT8 script expects the pretrained
model to have been cached by the baseline.

## Proposed Research Contribution

A hardware-aware precision scheduling policy
that jointly considers timestep sensitivity,
execution latency, precision-switching costs,
and execution graph reuse.

The proposed contribution remains under
development and has not yet been validated.
