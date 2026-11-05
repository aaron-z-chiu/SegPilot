"""Audit stored run provenance and reloaded evaluation evidence."""
import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import yaml

from src.utils.runtime import file_hash, write_json


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--results", required=True)
    args = parser.parse_args()
    run, results = Path(args.run), Path(args.results)
    metadata = read_json(run / "metadata.json")
    with zipfile.ZipFile(run / "source.zip") as archive:
        for path, expected in metadata["source_sha256"].items():
            assert hashlib.sha256(archive.read(path)).hexdigest() == expected, path
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    config = yaml.safe_load((run / "config.yaml").read_text())
    assert state["config"] == config
    assert file_hash(config["split_file"]) == metadata["split_sha256"] == state["split_sha256"]
    history, summary = read_json(run / "history.json"), read_json(run / "training-summary.json")
    assert summary["status"] == "completed" and not summary["development_smoke"]
    assert len(history) == summary["epochs_completed"]
    assert sum(row["optimizer_steps"] for row in history) == summary["optimizer_steps"]
    best, validation = read_json(run / "best-validation.json"), read_json(results / "validation.json")
    for key in ("epoch", "miou", "dice", "boundary_f1", "confusion_matrix", "per_class_iou"):
        assert best[key] == validation[key], key
    checkpoint_hash = file_hash(args.checkpoint)
    for split in ("validation", "test"):
        metric = read_json(results / f"{split}.json")
        assert metric["checkpoint_sha256"] == checkpoint_hash
        assert metric["split_sha256"] == state["split_sha256"]
        assert metric["seed"] == config["seed"] and metric["budget"] == config["budget"]
        assert not metric["development_smoke"]
        assert metric["pixels"] == metric["images"] * config["image_size"]**2
        assert sum(map(sum, metric["confusion_matrix"])) == metric["pixels"]
    write_json(run / "artifact-verification.json", {"status": "passed", "checkpoint_sha256": checkpoint_hash,
               "source_files_verified": len(metadata["source_sha256"]),
               "checks": ["source_snapshot_hashes", "saved_configuration", "split_integrity", "completed_training",
                          "exact_reloaded_validation", "evaluation_checkpoint_hashes", "pixel_counts"]})
    print("Run artifacts verified")


if __name__ == "__main__":
    main()
