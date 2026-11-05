# SegPilot

An empirical study of confidence-aware semi-supervised semantic segmentation on Oxford-IIIT Pet. The compact U-Net predicts foreground, background, and boundary/uncertain. The third trimap category is documented as **not classified**, so it is not treated as a precisely annotated contour.

The completed CVPR manuscript uses the existing [Report/main.tex](Report/main.tex) and preserves the supplied authors and template. The final [19-page PDF](Report/main.pdf) includes the main research paper and reproducibility appendix. All fifteen registered 60-epoch training runs, independent validation reloads, frozen official-test evaluations, and report verification are complete. See [PROGRESS.md](PROGRESS.md), [CONTINUE.md](CONTINUE.md), and [the submission checklist](SUBMISSION_CHECKLIST.md) for evidence and student review.

## Research and evidence

The four 10%-label, seed-42 controls have completed 60 epochs and 2,220 labeled updates each. Validation mIoU is 0.599592 for supervision, 0.574582 for naive pseudo-labeling, 0.599759 for fixed thresholding, and 0.598541 for confidence weighting. These single-seed differences do not establish a reliable SSL gain. The fresh 60-epoch supervised reference replaces the weaker 20-epoch development reference for comparisons; the original artifacts remain preserved.

The completed program includes 5%/20% supervision-versus-thresholding comparisons, two independent confidence ablations, and three training seeds for the principal confidence-versus-supervision comparison. Principal variant selection was restricted to configurations sharing the supervised objective; uncertain-band CE reweighting was analyzed separately. Its observed validation improvement motivated one matched supervised CE-weight control, bringing the full study to fifteen runs. Methods and prospective decisions are documented in [the continuation protocol](docs/CONTINUATION_PROTOCOL.md) and [the timestamped research log](docs/RESEARCH_LOG.md). Full preprocessing verification is in [the data audit](docs/DATA_AUDIT_20261104.md).

On all 3,669 official test images, default confidence weighting achieves **61.86 +/- 0.71% mIoU**, versus **61.70 +/- 0.70%** for supervision (three independently trained seeds; sample SD). Paired gaps are -0.00202, +0.00892, and -0.00222 in raw mIoU: the small mean advantage does not establish stable superiority. Uncertain-class IoU is lower under weighting in all three test pairs. Fixed thresholding shows no consistent benefit across annotation budgets. Lowering the confidence gate increases coverage without improving seed-42 performance. Doubling uncertain-class supervised CE reaches test mIoU 0.633535 with confidence learning, but the matched supervised control already reaches 0.630983; most of the larger recipe gain is available from the labeled objective alone. These reweighting contrasts have one training seed.

Authoritative final results are [results/final/summary.json](results/final/summary.json). All fifteen checkpoints were frozen before new test access at 2026-11-04T14:44:00.953288Z, with manifest SHA256 `85bbae97680c62a7995393d7af53b4db1e0f0e971f2c45be82067aaaab6d14ef`. The [final quality proof](experiments/research_completion_20261104/report-final-quality-verification.json) binds the PDF, standalone-copy build, font/vector checks, original-artifact preservation, and evaluation evidence. Remaining work is student review of the manuscript/authorship and course-specific packaging.

Raw configurations, histories, environment/source snapshots, and training summaries are under `experiments/`; selected weights and epoch-boundary states are under `checkpoints/`. `results/` stores measured evaluation and analysis JSON/CSV. `figures/` stores research diagnostics; final compilation assets are generated inside `Report/`. Smoke checks are excluded from research tables. The historical original 20-epoch test result is retained and does not select later configurations.

## Existing environment and tests

Use the working project-local environment. The verified machine is an RTX 5070 Ti **Laptop** GPU with approximately 12 GB memory, Python 3.13.9, PyTorch 2.14.1+cu130, and torchvision 0.29.1+cu130. Do not replace the working environment or drivers.

From the repository root in Windows PowerShell:

```powershell
$verificationDir = "experiments/environment-recheck-$(Get-Date -Format yyyyMMddTHHmmss)"
.\.venv\Scripts\python.exe scripts/verify_environment.py --output-dir $verificationDir
.\.venv\Scripts\python.exe -m pytest -q --basetemp .tools/pytest-review --junitxml experiments/tests-review.xml
```

Environment verification requires a new evidence directory and preserves its original proof. It exercises real CUDA tensors, bfloat16 forward/backward, an optimizer update, checkpoint reload, and two spawned DataLoader workers. The current 20-test suite includes metric/loss hand calculations, detached teacher gradients, EMA behavior, shared-geometry checks, diagnostic aggregation, and runner locks. Final executed evidence is in `experiments/research_completion_20261104/tests-final.xml` and `environment-final/environment.json` under the same evidence directory; exact student/teacher resume evidence is in `experiments/continuation_20261104/instrumentation-resume/verification.json`.

For a **new machine only**, the local setup and exact dependency pins are:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
```

The setup script installs project-local Python/PyTorch from the lock and verifies CUDA, preserving an existing environment record in a separate setup-evidence directory. It does not install a system driver. Dataset/checkpoint files are excluded from Git.

## Dataset preparation

For a fresh checkout without data:

```powershell
.\.venv\Scripts\python.exe scripts/download_data.py --source fastai
.\.venv\Scripts\python.exe scripts/prepare_data.py
```

The Oxford server failed TLS during initial setup; the published fast.ai redistribution was verified and its full SHA256 pinned in `experiments/dataset-download.json`. Preserve attribution to [Oxford-IIIT Pet and its creators](https://www.robots.ox.ac.uk/~vgg/data/pets/) and the original image owners. The official trainval/test counts are 3,680/3,669. Training/validation are 2,944/736; nested 5%/10%/20% labeled subsets contain 147/294/588 images. Split seed is 2026, label seed is 42, and model seeds vary independently. Manifest: `data/splits/pets_split2026_labels42.json`. The image-only unlabeled dataset never constructs annotation paths. Data and mask audits are recorded; do not regenerate an existing split casually.

## Train and recover

These commands validate completed records, resume compatible last checkpoints, or train an unstarted configuration:

```powershell
.\.venv\Scripts\python.exe scripts/research_runner.py --config configs/continuation_20261104/supervised_60ep.yaml
.\.venv\Scripts\python.exe scripts/research_runner.py --config configs/continuation_20261104/confidence_60ep.yaml
```

Epoch-boundary states preserve optimizer, scheduler, RNG, DataLoader generators, and EMA teacher. Partial epochs replay from the last valid boundary. The runner enforces per-experiment and global GPU locks, verifies configuration/split identity, and audits completed last/best weights. Inspect actual histories and checkpoints through `CONTINUE.md`; sandbox PID visibility alone is not reliable evidence that a worker stopped.

The original controllers have completed. For recovery of an independently interrupted reproduction only, confirm that its existing process is no longer progressing before using a controller:

```powershell
.\.venv\Scripts\python.exe scripts/core_research_program.py
.\.venv\Scripts\python.exe scripts/followup_research_program.py
.\.venv\Scripts\python.exe scripts/objective_control_program.py
```

The second controller completes the original bounded validation program. The third waits for its diagnostics, runs the added objective control, and audits all fifteen runs. Both stop **before** final test access. Do not start a duplicate controller while healthy jobs are progressing.

To retrain the fixed fifteen-run study under new output identities after principal selection is finalized:

```powershell
# Check the plan without training or writing new runs:
.\.venv\Scripts\python.exe scripts/reproduce_training.py --name reproduction1
# Several hours of sequential GPU training; can resume the same namespace:
.\.venv\Scripts\python.exe scripts/reproduce_training.py --name reproduction1 --execute
```

This changes only `run_dir` and `checkpoint_dir`, verifies the frozen numerical source, and preserves original evidence. Reproductions are excluded from the original study aggregator. It records validation differences rather than requiring byte-identical checkpoint archives, which contain execution state. It does not access official test labels or change the original frozen selection.

## Evaluation and research figures

All primary prediction uses the student. Example independent validation evaluation:

```powershell
.\.venv\Scripts\python.exe -m src.evaluation.evaluate --checkpoint checkpoints/supervised_10_seed42_60ep/best.pt --split val --output results/reloaded-supervised-validation.json
```

All fifteen selected validation checkpoints have already reproduced their metrics exactly. The executed protocol and reload commands were:

```powershell
.\.venv\Scripts\python.exe scripts/audit_final_protocol.py --output experiments/research_completion_20261104/final-protocol-verification.json
.\.venv\Scripts\python.exe scripts/verify_reloaded_validation.py --output results/research_completion_20261104/reloaded-validation
```

Final test evaluation is complete. Selection was frozen **before** new official-test evaluation. The manifest locks configurations, all principal seeds, checkpoint epochs, and hashes; changing a selected checkpoint then fails verification. The executed sequence was:

```powershell
.\.venv\Scripts\python.exe scripts/final_evaluation.py freeze
.\.venv\Scripts\python.exe scripts/final_evaluation.py evaluate
.\.venv\Scripts\python.exe scripts/final_evaluation.py summarize
```

The principal comparison reports all seeds with sample SD (`ddof=1`). Label-budget comparisons remain single-seed and use fixed epochs, so labeled updates and unlabeled consumptions increase across budgets. Equal labeled updates within a budget do not make SSL compute-matched to supervision. Teacher diagnostics use clean validation, not inaccessible unlabeled training targets.

Regenerate vector figures and machine-generated LaTeX tables from completed records (choose a new analysis output directory):

```powershell
.\.venv\Scripts\python.exe scripts/report_assets.py
.\.venv\Scripts\python.exe scripts/summarize_research.py --final --output results/reproduced-validation-analysis
.\.venv\Scripts\python.exe scripts/report_diagnostics.py --diagnostics figures/continuation_20261104/core-diagnostics --prefix core_teacher
.\.venv\Scripts\python.exe scripts/report_qualitative.py --diagnostics figures/research_completion_20261104/final-validation-diagnostics --prefix principal_qualitative
```

The follow-up controller already produces final student/teacher caches and its complete validation analysis. Existing completed analyses are protected from overwrite. Qualitative exports use cached fixed validation examples and do not rerun training.

## Build and submit

All project-specific report dependencies are inside `Report/`; use its existing `main.tex`. Standard TeX packages and a compiler are external tools. With Tectonic installed, a copied directory builds with:

```powershell
tectonic Report/main.tex --outdir Report --keep-logs --keep-intermediates
```

For the supplied project-local portable compiler and a standalone-copy audit:

```powershell
.\.tools\tectonic\bin\tectonic.exe Report/main.tex --outdir Report --keep-logs --keep-intermediates
.\.venv\Scripts\python.exe scripts/verify_report.py --output experiments/research_completion_20261104/standalone-report-final-verification.json
.\.venv\Scripts\python.exe scripts/preserve_inventory.py --verify
```

The compiler can fetch standard TeX packages without uploading project source. See [Report/BUILD.md](Report/BUILD.md) and [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md). Deliver source, configs, scripts, tests, dependency lock, compact experiment/result evidence, final figures, and the self-contained Report directory. Exclude `.venv`, `.tools`, datasets, archives, and unnecessary weights; preserve checkpoint hashes/locations and provide weights separately if the course requires them. Student review must confirm the supplied authorship and course submission requirements.

A verified [source-and-evidence bundle](submission/SegPilot-submission-20261104.zip) is provided with a per-file SHA256 manifest; [package verification](submission/package-verification.json) records its checksum. It includes the exact split manifest but excludes image datasets, weights, environments, compilers, diagnostic caches and TeX intermediates. Training source snapshots remain as compact ZIP evidence. To create another package after an approved revision, choose a new output name:

```powershell
.\.venv\Scripts\python.exe scripts/package_submission.py --output submission/SegPilot-reviewed.zip
```

This archive is prepared for student review; confirm the course's required filename, format and weight-delivery rules before submitting it.
