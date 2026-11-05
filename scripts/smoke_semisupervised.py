"""Run tiny real-data method checks; these are not efficacy comparisons."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml

from src.training.train import train
from src.utils.runtime import writable_path, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="experiments/ssl-smoke")
    args = parser.parse_args()
    output = writable_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load(Path("configs/smoke.yaml").read_text())
    summaries = {}
    for method in ("naive", "threshold", "confidence"):
        config = dict(base, method=method, run_dir=str(output / method), checkpoint_dir=str(output / method / "checkpoints"),
                      ema_decay=0.99, confidence_threshold=0.5, confidence_gamma=2.0,
                      unsupervised_weight=1.0, warmup_epochs=0, ramp_epochs=1)
        path = output / f"{method}.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        summaries[method] = train(path)
    write_json(output / "summary.json", {"development_smoke": True, "methods": summaries,
               "note": "Two epochs with three labeled and unlabeled batches per epoch; no efficacy inference or test evaluation."})


if __name__ == "__main__":
    main()
