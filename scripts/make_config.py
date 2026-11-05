"""Generate a run configuration without starting an experiment."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from src.utils.runtime import writable_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget", type=int, choices=(5, 10, 20), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--template", default="configs/supervised_10.yaml")
    parser.add_argument("--method", choices=("supervised", "naive", "threshold", "confidence"))
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--gamma", type=float)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.template).read_text())
    if args.method:
        config["method"] = args.method
    if args.threshold is not None:
        if not 0 <= args.threshold <= 1:
            parser.error("Threshold must be in [0,1]")
        config["confidence_threshold"] = args.threshold
    if args.gamma is not None:
        if args.gamma < 0:
            parser.error("Gamma must be nonnegative")
        config["confidence_gamma"] = args.gamma
    name = f"{config['method']}_{args.budget}_seed{args.seed}"
    if args.threshold is not None:
        name += f"_tau{args.threshold:g}"
    if args.gamma is not None:
        name += f"_gamma{args.gamma:g}"
    config.update(budget=args.budget, seed=args.seed, run_dir=f"experiments/{name}", checkpoint_dir=f"checkpoints/{name}")
    output = writable_path(f"configs/generated/{name}.yaml")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and yaml.safe_load(output.read_text()) != config:
        raise FileExistsError("Refusing to overwrite an existing, different configuration")
    output.write_text(yaml.safe_dump(config), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
