# SegPilot working instructions

- The user explicitly superseded the earlier Report restriction on 2026-11-04 and authorized final CVPR report work. Use the existing `Report/main.tex` as the primary entry point, preserve the CVPR style and supplied author details, keep compilation dependencies inside Report/, and verify a standalone build. Do not invent contributor activities.
- Keep raw experiment writers outside Report/. The legacy runtime path guard intentionally protects Report/ from experiment outputs; dedicated report-authoring/export scripts may write inside the explicitly authorized Report directory.
- Use English for code comments and documentation.
- Work in the project-local `.venv`. Verify real CUDA operations before model training.
- Keep official test data separate; select settings/checkpoints using validation only.
- Unlabeled training datasets must never read or return segmentation annotations.
- Record only executed tests and measured results in `PROGRESS.md`; distinguish development runs from final repeated-seed research.
- Do not launch the full experimental matrix during initial setup.
