# Repository Guidelines for Automated Agents

SegPilot is an archival research repository for confidence-aware semi-supervised semantic segmentation on the Oxford-IIIT Pet Dataset.

## Branch Layout

- `main`: PyTorch research implementation, 16 trained student checkpoints (`checkpoints/*/best.pt`), registered configurations (`configs/`), and frozen evaluation records (`results/final/`).
- `website`: Interactive browser demonstration (`website/`) and self-hosted ONNX Runtime Web assets deployed to `https://segpilot.zecqiu.com/`.

## Reproducibility and Integrity Constraints

- **Frozen core modules:** `scripts/reproduce_training.py` and `scripts/audit_final_protocol.py` verify the SHA-256 digests of core numerical modules under `src/` (`datasets/pets.py`, `models/unet.py`, `losses/segmentation.py`, `methods/pseudo.py`, `training/train.py`, `training/engine.py`, `evaluation/metrics.py`, and `utils/runtime.py`) against `experiments/*/metadata.json`. Do not modify these files when reproducing or auditing the registered study.
- **Data and split isolation:** Select hyperparameters and checkpoints on the validation split only. Unlabeled datasets (`UnlabeledPets`) must never open or return ground-truth trimap annotations.
- **Protected records:** Do not overwrite published checkpoints under `checkpoints/`, frozen official-test manifests and results under `results/final/`, or recorded experiment histories under `experiments/`. Run independent retraining under a new namespace via `scripts/reproduce_training.py --name <namespace>`.

## Verification Commands

Run from the repository root using the project-local `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pytest -q --basetemp .tools/pytest-review
.\.venv\Scripts\python.exe scripts/reproduce_training.py --name teacher_review
```
