# SegPilot: Confidence-Aware Semi-Supervised Semantic Segmentation

[![Website](https://img.shields.io/badge/Website-Interactive%20Demo-2C5282?style=flat&logo=googlechrome&logoColor=white)](https://segpilot.zecqiu.com/)

**This repository was developed for the Computer Vision (CS460) course project at Macau University of Science and Technology.**

SegPilot is a research project investigating confidence-aware semi-supervised learning for semantic segmentation under limited annotation budgets. Using the Oxford-IIIT Pet Dataset and a compact U-Net architecture, the project examines how prediction confidence influences pseudo-label supervision and segmentation performance across foreground, background, and uncertain regions.

The study compares supervised learning, naive pseudo-labeling, fixed-threshold pseudo-labeling, and confidence-weighted semi-supervised learning. Additional experiments investigate different annotation budgets, confidence thresholds, and class-specific supervision strategies.

Across three independent training seeds at the 10% annotation budget, confidence weighting achieves a test mIoU of **61.86 ± 0.71%**, compared with **61.70 ± 0.70%** for supervised learning.

## 1. Overview

### Task and Dataset

SegPilot uses the [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) for three-class semantic segmentation. Each pixel belongs to one of three categories:

- **Foreground:** Pet regions.
- **Background:** Background regions.
- **Uncertain:** Boundary and ambiguous regions represented by the original trimap annotations.

### Learning Methods

All experiments use a compact U-Net segmentation architecture.

| Method | Description |
|---|---|
| Supervised Learning | Training with labeled images only. |
| Naive Pseudo-Labeling | Using teacher-generated predictions as additional supervision. |
| Fixed-Threshold Pseudo-Labeling | Selecting pseudo-labels according to a confidence threshold. |
| Confidence Weighting | Incorporating prediction confidence into pseudo-label supervision. |

The semi-supervised approaches follow a Teacher–Student framework with an exponential moving average (EMA) teacher.

### Experimental Scope

The research program comprises fifteen formal 60-epoch experiments and one historical 20-epoch supervised baseline. It covers three-seed comparisons, annotation-budget studies, and controlled ablation experiments.

## 2. Software Requirements

The following environment was used for the experiments:

| Component | Configuration |
|---|---|
| Operating System | Windows 11 (64-bit) |
| Shell | Windows PowerShell 5.1 |
| Python | 3.13.9 |
| PyTorch | 2.14.1+cu130 |
| Torchvision | 0.29.1+cu130 |
| CUDA | 13.0 |
| GPU | NVIDIA RTX 5070 Ti Laptop GPU |
| GPU Memory | Approximately 12 GB |

The implementation uses CUDA acceleration and bfloat16 mixed-precision execution. Dependencies are specified in [`requirements-lock.txt`](requirements-lock.txt).

## 3. Installation

Clone the repository:

```powershell
git clone https://github.com/aaron-z-chiu/SegPilot.git
cd SegPilot
```

### Environment Setup

The setup script creates a project-local Python environment and installs the required dependencies.

For a fresh Windows PowerShell 5.1 installation, prepare the Python runtime:

```powershell
$ErrorActionPreference = 'Stop'

New-Item -ItemType Directory -Force -Path .tools | Out-Null

Invoke-WebRequest -UseBasicParsing `
    -Uri 'https://www.nuget.org/api/v2/package/python/3.13.9' `
    -OutFile '.tools/python.zip'

Expand-Archive `
    -LiteralPath '.tools/python.zip' `
    -DestinationPath '.tools/python-package'
```

Run the environment setup:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1

if ($LASTEXITCODE -ne 0) {
    throw 'Environment setup failed.'
}
```

Verify the installed dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip check
```

## 4. Dataset Preparation

The project uses the Oxford-IIIT Pet images and trimap annotations.

### Download

Download and extract the dataset:

```powershell
.\.venv\Scripts\python.exe scripts/download_data.py --root data --source fastai
```

The downloader retrieves the dataset redistribution from fast.ai and prepares the local dataset directory.

### Generate Dataset Splits

Prepare the fixed training, validation, and test splits:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_data.py --root data --split-seed 2026 --label-seed 42
```

The preparation process uses a breed-stratified 80/20 split of the official training-validation data and constructs nested labeled subsets for different annotation budgets.

The resulting dataset contains:

| Split | Images |
|---|---:|
| Training | 2,944 |
| Validation | 736 |
| Official Test | 3,669 |

The labeled subsets are:

| Annotation Budget | Labeled Images |
|---|---:|
| 5% | 147 |
| 10% | 294 |
| 20% | 588 |

The same dataset split is used throughout the registered experiments. During evaluation, the evaluator checks its consistency with the split metadata stored in each checkpoint.

## 5. Pretrained Models

All sixteen trained checkpoints are provided in the repository under `checkpoints/`. Each model uses its corresponding `best.pt` checkpoint, selected according to validation mIoU.

The following table summarizes the complete model collection and its official test performance.

### Principal Comparisons

| Method | Budget | Seed | Test mIoU | Checkpoint |
|---|---:|---:|---:|---|
| Supervised | 10% | 42 | 61.23% | [`best.pt`](checkpoints/supervised_10_seed42_60ep/best.pt) |
| Supervised | 10% | 43 | 61.37% | [`best.pt`](checkpoints/supervised_10_seed43_60ep/best.pt) |
| Supervised | 10% | 44 | 62.50% | [`best.pt`](checkpoints/supervised_10_seed44_60ep/best.pt) |
| Confidence Weighting | 10% | 42 | 61.03% | [`best.pt`](checkpoints/confidence_10_seed42_60ep/best.pt) |
| Confidence Weighting | 10% | 43 | 62.26% | [`best.pt`](checkpoints/confidence_10_seed43_60ep/best.pt) |
| Confidence Weighting | 10% | 44 | 62.28% | [`best.pt`](checkpoints/confidence_10_seed44_60ep/best.pt) |

### Additional Method Comparisons

| Method | Budget | Seed | Test mIoU | Checkpoint |
|---|---:|---:|---:|---|
| Naive Pseudo-Labeling | 10% | 42 | 58.53% | [`best.pt`](checkpoints/naive_10_seed42_60ep/best.pt) |
| Fixed Thresholding | 10% | 42 | 61.26% | [`best.pt`](checkpoints/threshold_10_seed42_60ep/best.pt) |

### Annotation-Budget Experiments

| Method | Budget | Seed | Test mIoU | Checkpoint |
|---|---:|---:|---:|---|
| Supervised | 5% | 42 | 54.85% | [`best.pt`](checkpoints/supervised_5_seed42_60ep/best.pt) |
| Fixed Thresholding | 5% | 42 | 53.68% | [`best.pt`](checkpoints/threshold_5_seed42_60ep/best.pt) |
| Supervised | 20% | 42 | 68.77% | [`best.pt`](checkpoints/supervised_20_seed42_60ep/best.pt) |
| Fixed Thresholding | 20% | 42 | 68.71% | [`best.pt`](checkpoints/threshold_20_seed42_60ep/best.pt) |

### Ablation Experiments

| Configuration | Budget | Seed | Test mIoU | Checkpoint |
|---|---:|---:|---:|---|
| Confidence Weighting, τ = 0.6 | 10% | 42 | 60.86% | [`best.pt`](checkpoints/confidence_tau06_10_seed42_60ep/best.pt) |
| Confidence Weighting + Uncertain CE ×2 | 10% | 42 | 63.35% | [`best.pt`](checkpoints/confidence_band2_10_seed42_60ep/best.pt) |
| Supervised + Uncertain CE ×2 | 10% | 42 | 63.10% | [`best.pt`](checkpoints/supervised_band2_10_seed42_60ep/best.pt) |

### Historical Baseline

| Method | Epochs | Budget | Seed | Test mIoU | Checkpoint |
|---|---:|---:|---:|---:|---|
| Supervised | 20 | 10% | 42 | 50.17% | [`best.pt`](checkpoints/supervised_10_seed42/best.pt) |

The historical baseline provides an additional reference for the development of the final training configuration.

## 6. Model Evaluation

Evaluation uses the saved student model and the official test split. The evaluator restores the model configuration and checks the dataset split before inference.

Run all commands from the repository root.

### Supervised Baseline

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.evaluate `
    --checkpoint checkpoints/supervised_10_seed42_60ep/best.pt `
    --split test `
    --output results/reproduced_supervised_test.json
```

### Confidence-Weighted Model

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.evaluate `
    --checkpoint checkpoints/confidence_10_seed42_60ep/best.pt `
    --split test `
    --output results/reproduced_confidence_test.json
```

### Other Experiments

To evaluate another model, replace the `--checkpoint` argument with its corresponding path from Section 5.

For example:

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.evaluate `
    --checkpoint checkpoints/threshold_10_seed42_60ep/best.pt `
    --split test `
    --output results/reproduced_threshold_test.json
```

The evaluation interface supports:

| Argument | Description |
|---|---|
| `--checkpoint` | Path to the trained model checkpoint. |
| `--split` | Evaluation split: `val` or `test`. |
| `--output` | Destination for the evaluation results JSON. |

Evaluation reports mIoU, Dice, per-class IoU, and contour-related metrics.

## 7. Experimental Results

### Three-Seed Comparison

The primary experiment compares supervised learning with confidence-weighted semi-supervised learning at the 10% annotation budget.

| Method | Test mIoU (Mean ± SD) |
|---|---:|
| Supervised | 61.70 ± 0.70% |
| Confidence Weighting | 61.86 ± 0.71% |

The two approaches achieve comparable overall performance, with seed-dependent differences. Confidence weighting exhibits lower uncertain-class IoU across all three paired evaluations, highlighting the class-dependent effects of confidence-based pseudo-label supervision.

### Annotation-Budget Analysis

| Annotation Budget | Supervised | Fixed Thresholding |
|---|---:|---:|
| 5% | 54.85% | 53.68% |
| 10% | 61.23% | 61.26% |
| 20% | 68.77% | 68.71% |

Both approaches improve as more labeled images become available, with similar overall performance across the three annotation budgets.

### Ablation Analysis

The ablation experiments investigate the influence of confidence thresholds and uncertain-class supervision.

Reducing the confidence threshold from 0.8 to 0.6 increases pseudo-label coverage, while the seed-42 test mIoU changes from 61.03% to 60.86%.

Increasing the uncertain-class cross-entropy weight improves performance for both confidence-weighted and supervised learning. The confidence-weighted variant reaches 63.35%, compared with 63.10% for its matched supervised control.

## 8. Project Structure

```text
SegPilot/
├── checkpoints/          # Pretrained model weights
├── configs/              # Experiment configurations
├── data/                 # Dataset and generated splits
├── docs/                 # Research protocols and chronological log
├── experiments/          # Experiment records and training histories
├── figures/              # Validation and diagnostic plots
├── results/              # Evaluation results
├── scripts/              # Setup and experiment utilities
├── src/                  # Model, training, and evaluation code
├── tests/                # Automated software tests
├── AGENTS.md
├── LICENSE
├── pytest.ini
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

### Repository Branches

- [`main`](https://github.com/aaron-z-chiu/SegPilot/tree/main): Research implementation, trained model checkpoints, and experimental results.
- [`website`](https://github.com/aaron-z-chiu/SegPilot/tree/website): Source code, browser-compatible ONNX models, and deployment configuration for the [interactive demonstration](https://segpilot.zecqiu.com/).

### Additional Resources

| Resource | Description |
|---|---|
| [`src/`](src/) | Model architectures, training components, and evaluation implementation. |
| [`configs/`](configs/) | Registered experiment configurations. |
| [`scripts/`](scripts/) | Environment setup, dataset preparation, and experiment utilities. |
| [`results/final/`](results/final/) | Final evaluation manifest, aggregate statistics, and test records. |
| [`experiments/`](experiments/) | Experimental configurations and records. |

### Software Tests

Run the automated test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q --basetemp .tools/pytest-review
```

### Independent Training

The repository also provides a training reproduction utility.

To inspect an experiment plan:

```powershell
.\.venv\Scripts\python.exe scripts/reproduce_training.py --name teacher_review
```

To execute a new experiment suite:

```powershell
.\.venv\Scripts\python.exe scripts/reproduce_training.py --name teacher_review --execute
```

New experiments use a separate output namespace, preserving the original experimental records.


## Citation (Optional)

SegPilot was developed as a course project and will not be published as a peer-reviewed research paper. If you find the code or pretrained models useful, you may reference this repository:

```bibtex
@misc{qiu2027segpilot,
  title  = {SegPilot: Confidence-Aware Semi-Supervised Semantic Segmentation},
  author = {Qiu, Zecheng and Liu, Qinruo and Qu, Zihan},
  year   = {2027},
  url    = {https://github.com/aaron-z-chiu/SegPilot},
  note   = {Course project}
}
```
