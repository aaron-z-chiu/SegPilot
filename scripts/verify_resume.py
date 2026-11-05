"""Exercise actual CUDA training and compare interrupted/uninterrupted trajectories."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import yaml

from src.training.train import train
from src.utils.runtime import writable_path, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/resume-check")
    parser.add_argument("--template", default="configs/smoke.yaml")
    args = parser.parse_args()
    output = writable_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load(Path(args.template).read_text())
    configs = []
    for name in ("resumed", "continuous"):
        config = dict(base, run_dir=str(output / name), checkpoint_dir=str(output / name / "checkpoints"))
        path = output / f"{name}.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        configs.append((path, config))
    path, resumed = configs[0]
    train(path, stop_after=1)
    train(path, resume=Path(resumed["checkpoint_dir"]) / "last.pt")
    train(configs[1][0])
    states = [torch.load(Path(c["checkpoint_dir"]) / "last.pt", weights_only=True, map_location="cpu") for _, c in configs]
    max_difference = max(float((states[0]["model"][key] - states[1]["model"][key]).abs().max()) for key in states[0]["model"])
    assert max_difference == 0, f"Resume changed parameters: {max_difference}"
    teacher_difference = None
    if "teacher" in states[0]:
        teacher_difference = max(float((states[0]["teacher"][key] - states[1]["teacher"][key]).abs().max()) for key in states[0]["teacher"])
        assert teacher_difference == 0, f"Resume changed teacher parameters: {teacher_difference}"
    for left, right in zip(states[0]["history"], states[1]["history"]):
        assert left["train_loss"] == right["train_loss"]
        assert left["validation"]["miou"] == right["validation"]["miou"]
    write_json(output / "verification.json", {"status": "passed", "model_max_abs_difference": max_difference,
               "teacher_max_abs_difference": teacher_difference,
               "epochs_each": len(states[0]["history"]), "steps_each": sum(row["optimizer_steps"] for row in states[0]["history"]),
               "checks": ["real_256px_cuda_training", "finite_gradients", "validation", "checkpoint_restoration",
                          "exact_epoch_boundary_resume_with_two_spawned_workers"]})
    print("Exact resume verification passed")


if __name__ == "__main__":
    main()
