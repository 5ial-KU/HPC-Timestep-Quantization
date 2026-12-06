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

<!-- FINAL_RESULTS_START -->

## Final Experimental Results

All experiments were conducted on an NVIDIA H200 GPU.

### GenEval and Q-Diffusion Comparison

The evaluation uses 30 balanced GenEval prompts,
four seeds per prompt, and 120 images per method.

| Method | Latency (s) | GenEval Score |
|---|---:|---:|
| FP16 | 0.5305 | 40.00% |
| Uniform selective FP8 | 0.7252 | 40.83% |
| Proposed — 15 FP8 steps | 0.5920 | 40.83% |
| Proposed — 30 FP8 steps | 0.6495 | 40.83% |
| Q-Diffusion W8A8 | 5.2667 | 32.50% |

### Key Findings

- Late denoising steps are generally less sensitive
  to quantization than early steps.
- The proposed schedules preserve aggregate semantic
  accuracy on the selected GenEval subset.
- The 15-step schedule reduces latency by 18.37%
  relative to uniform selective FP8.
- The 30-step schedule reduces latency by 10.43%
  relative to uniform selective FP8.
- Shared-weight deployment reduces peak allocated
  memory by 25.15% relative to the duplicated
  dual-model implementation.
- The proposed configurations achieve 8.90x and 8.11x
  implementation-level speedups over the tested
  Q-Diffusion baseline.

### Final Figures

![Timestep sensitivity](results/final_figures/01_timestep_sensitivity.png)

![Precision schedules](results/final_figures/02_precision_schedules.png)

![Inference latency](results/final_figures/03_latency_comparison.png)

![GenEval accuracy](results/final_figures/04_geneval_heatmap.png)

![Latency accuracy trade-off](results/final_figures/05_latency_accuracy_tradeoff.png)

### Experimental Limitations

- Compiled FP16 remains the fastest tested configuration.
- Q-Diffusion uses Stable Diffusion 1.4 and simulated
  INT8, while our implementation uses Stable Diffusion
  1.5 and native selective FP8 with compilation.
- The external baseline is therefore an implementation-level
  comparison rather than an isolated quantization comparison.
- GenEval uses a balanced subset rather than the full benchmark.
- All methods use the same MMCV PyTorch attention fallback.
- Small semantic accuracy differences are not claimed
  to be statistically significant.

<!-- FINAL_RESULTS_END -->
