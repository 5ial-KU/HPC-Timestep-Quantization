# Joint Timestep and Kernel-Bucket Optimization
### for Latency-Constrained Diffusion Model Quantization

**COSC 738 — High Performance Computing | Project 20**  
**Khalifa University | Fall 2026**

## Overview

This project investigates hardware-aware mixed-precision
inference for Stable Diffusion using native GPU quantization,
timestep sensitivity, kernel-shape selection, precision-switching
costs and compiled execution graph reuse.

## Research Contribution

Unlike quality-only timestep scheduling, the proposed method
jointly selects:

- Denoising timesteps to execute at reduced precision.
- Shape-based groups of linear layers to quantize.
- Precision schedules satisfying a deployment latency budget.

The optimizer searches 4,096 candidate configurations across
four kernel-bucket policies and 1,024 timestep assignments.

An empirically calibrated safety margin is incorporated to
improve deadline compliance.

## Main Findings

- Up to 61.9% higher estimated FP8 MAC coverage under the
  same latency budget compared with fixed-bucket scheduling.
- 100% observed deadline compliance across 48 independent
  joint-scheduler request evaluations.
- Up to 7.88% lower measured latency against approximately
  workload-matched fixed-160 controls at the three larger budgets.
- 2.963 ms measured incremental overhead per precision transition
  in the controlled switching experiment.
- 25.15% lower peak allocated memory through shared weights,
  compared with duplicated dual-model deployment.
- Zero additional compiled graphs during measured joint
  validation after warm-up.

## Joint Optimization Results

| Budget (ms) | FP8 layers | FP8 steps | Latency (ms) | FP8 TMACs | PSNR (dB) |
|---:|---:|---:|---:|---:|---:|
| 600 | 80 | 5 | 562.34 | 0.755 | 42.09 |
| 650 | 80 | 25 | 605.09 | 3.775 | 38.85 |
| 700 | 80 | 50 | 654.00 | 7.550 | 27.58 |
| 750 | 120 | 45 | 692.47 | 10.192 | 28.20 |

All four selected configurations met their deadlines
in all 12 measured requests per configuration.

## GenEval and Q-Diffusion Comparison

Earlier timestep-only configurations were evaluated on a
balanced subset of 30 GenEval prompts with four seeds each.

| Method | Latency (ms) | GenEval |
|---|---:|---:|
| Compiled FP16 | 530.46 | 40.00% |
| Uniform selective FP8 | 725.16 | 40.83% |
| Proposed timestep-only (15 steps) | 591.95 | 40.83% |
| Proposed timestep-only (30 steps) | 649.53 | 40.83% |
| Q-Diffusion W8A8 | 5266.71 | 32.50% |

## Experimental Environment

| Component | Configuration |
|---|---|
| GPU | NVIDIA H200 |
| Python | 3.11.18 |
| PyTorch | 2.8.0+cu128 |
| CUDA build | 12.8 |
| TorchAO | 0.13.0 |
| Diffusers | 0.35.1 |
| Transformers | 4.55.4 |
| Triton | 3.4.0 |
| Model | Stable Diffusion 1.5 |
| Sampler | DDIM |
| Denoising steps | 50 |
| Resolution | 512 x 512 |
| Guidance scale | 7.5 |

Model revision:
451f4fe16113bff5a5d2269ed5ad43b0592e9a14

## Timestep Sensitivity

![Sensitivity](results/final_figures/01_timestep_sensitivity.png)

## Precision Schedules

![Schedules](results/final_figures/02_precision_schedules.png)

## Latency Comparison

![Latency](results/final_figures/03_latency_comparison.png)

## Semantic Evaluation

![GenEval](results/final_figures/04_geneval_heatmap.png)

## Repository Structure

| Directory | Contents |
|---|---|
| scripts/ | Experimental implementations |
| results/ | Measurements, figures and generated images |
| profiling/ | Compressed raw profiling traces |
| reproducibility/ | Experimental environment specifications |
| paper_assets/ | Research figures and selected images |
| paper_downloads/ | Downloadable experimental archives |

## Reproducing the Final Optimizer

The following commands use the committed calibration CSVs
and do not require GPU inference:

    python scripts/joint_scheduler.py
    python scripts/joint_validation.py --summarize

The first command enumerates the candidate space and
selects the feasible schedules. The second summarizes
the existing independent validation measurements.

## Reproducing GPU Experiments

After setting up the experimental environment, model cache
and required datasets:

    python scripts/shared_scheduler.py
    python scripts/switching_overhead.py
    python scripts/latency_budget_scheduler.py
    python scripts/latency_budget_measured.py
    python scripts/deadline_validation.py
    python scripts/guarded_scheduler.py
    python scripts/deadline_guarded_validation.py

Kernel-bucket calibration:

    for n in 40 80 120 160; do
        python scripts/kernel_bucket_calibration.py --layers "$n"
    done

Joint optimization and validation:

    python scripts/joint_scheduler.py

    for n in 80 120 160; do
        python scripts/joint_validation.py --layers "$n"
    done

    python scripts/joint_validation.py --summarize

## Raw Profiling Evidence

Six losslessly compressed PyTorch profiling traces are
available in profiling/.

The manifest records SHA-256 hashes of the original
uncompressed traces.

Example extraction:

    gzip -dc profiling/fp8_compiled.json.gz > fp8_trace.json

The resulting JSON can be inspected in Perfetto.

## Limitations

- Compiled FP16 remains the fastest tested configuration.
- The joint optimizer prioritizes quantized MAC coverage
  rather than enforcing an explicit minimum image quality.
- Greater quantization coverage can reduce numerical fidelity.
- The workload-matched controls are approximate.
- Q-Diffusion uses a different model version and software stack.
- GenEval evaluates a balanced subset and was conducted on
  the earlier timestep-only method.
- The latency and additive error models are approximations.
- Observed deadline compliance is not a universal guarantee.
- The kernel-bucket search is restricted to four predefined
  shape-based policies.

## Research Paper

The accompanying manuscript presents the methodology,
experimental results, ablations and limitations.

## References

- Q-Diffusion: Quantizing Diffusion Models, ICCV 2023.
- GenEval: An Object-Focused Framework for Evaluating
  Text-to-Image Alignment, NeurIPS 2023.
- Stable Diffusion / Latent Diffusion Models, CVPR 2022.
- PyTorch, TorchAO and Hugging Face Diffusers.

## Reproduce the Main Research Figure

Run the following command from the repository root:

    python scripts/reproduce_joint_figure.py

The script verifies the raw experimental measurements
and regenerates the main joint-optimization figure
without requiring GPU inference.

![Joint optimization](results/final_figures/06_joint_tradeoff.png)
