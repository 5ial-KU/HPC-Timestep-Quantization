# Joint timestep and layer selection for diffusion quantization

Khalil Alblooshi | COSC 738 — High Performance Computing | Khalifa University, Fall 2026

**Repository:** [GitHub](https://github.com/5ial-KU/HPC-Timestep-Quantization)

## About the project

Stable Diffusion generates an image by removing noise over several steps. This project tests whether using lower precision (INT8 or FP8) for some of these steps and layers can make inference more efficient on an NVIDIA H200.

The final method selects which linear layers and denoising steps use FP8, while keeping the estimated inference time within a given limit. The aim is to allow more FP8 operations, not to claim a speedup over FP16.

## Main results

| Time limit (ms) | FP8 layers | FP8 steps (out of 50) | Mean time (ms) | FP8 TMACs | PSNR (dB) |
|---:|---:|---:|---:|---:|---:|
| 600 | 80 | 5 | 562.34 | 0.755 | 42.09 |
| 650 | 80 | 25 | 605.09 | 3.775 | 38.85 |
| 700 | 80 | 50 | 654.00 | 7.550 | 27.58 |
| 750 | 120 | 45 | 692.47 | 10.192 | 28.20 |

- All 48 joint-method test runs met their deadlines (12 per time limit).
- Selecting layers and steps together allowed up to 61.9% more estimated FP8 work than selecting steps with a fixed set of 160 layers.
- The joint method was 5.45–7.88% faster than the approximately workload-matched controls at the three larger time limits. These controls did slightly more estimated FP8 work.
- FP16 was still the fastest method. Using more FP8 could also lower PSNR (similarity to the FP16 image).

![Joint scheduling results](paper/Figures/joint_tradeoff.png)

The earlier 15- and 30-step methods scored 40.83% on the 120-image GenEval subset, with lower latency than using selective FP8 at every step. The final joint method was not tested on GenEval. Q-Diffusion uses a different model and software setup, so its timing is not a like-for-like comparison.

## How to run the notebook (no GPU needed)

Use a separate Python environment and run these commands from the project folder:

```bash
python -m pip install -r notebook_requirements.txt
jupyter notebook Reproduce_Report.ipynb
```

Run all cells. The notebook reads the saved measurements and images to recreate the seven tables and seven figures in the report. It does not generate new diffusion images.

To recreate the figures without Jupyter:

```bash
python scripts/reproduce_report_figures.py
```

To repeat only the final schedule selection and summarize the saved validation runs:

```bash
python scripts/joint_scheduler.py
python scripts/joint_validation.py --summarize
```

## Project files

| File or folder | What it contains |
|---|---|
| `Final_Project_Report.pdf` | Final report |
| `Reproduce_Report.ipynb` | Notebook for tables and figures |
| `scripts/` | Experiment code |
| `results/` | Saved measurements and images |
| `profiling/` | Six compressed GPU profiling traces |
| `reproducibility/` | Python environments, model versions and GPU instructions |
| `paper/` | LaTeX source and figures |

The notebook also writes the reproduced tables to `reproduced_tables/`. These tables can be recreated at any time.

To repeat the GPU experiments, follow the [setup and run instructions](reproducibility/README.md). The original environment versions are recorded, but a fresh installation has not been tested.

[GitHub repository](https://github.com/5ial-KU/HPC-Timestep-Quantization) — original experiment snapshot: `0e40a29`.
