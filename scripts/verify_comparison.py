"""Verify completed 60-epoch runs share the locked labeled-update protocol."""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import yaml

from src.utils.runtime import file_hash, write_json

CORE = ("src/datasets/pets.py", "src/models/unet.py", "src/losses/segmentation.py", "src/methods/pseudo.py",
        "src/training/train.py", "src/training/engine.py", "src/evaluation/metrics.py", "src/utils/runtime.py")
COMMON = ("data_root", "split_file", "budget", "seed", "image_size", "base_channels", "depth", "batch_size",
          "num_workers", "epochs", "patience", "learning_rate", "weight_decay", "dice_weight", "boundary_weight",
          "amp", "device", "gradient_clip", "checkpoint_epochs", "comparison_protocol")


def read(path):
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=["supervised","confidence","naive","threshold"])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    reference, evidence = None, {}
    for method in args.methods:
        root = Path(f"experiments/{method}_10_seed42_60ep")
        config = yaml.safe_load((root/"config.yaml").read_text())
        metadata, summary, history, best = [read(root/file) for file in
                                            ("metadata.json","training-summary.json","history.json","best-validation.json")]
        assert summary["status"] == "completed" and len(history) == 60 and summary["optimizer_steps"] == 2220
        assert not config.get("development_smoke") and config.get("max_train_batches") is None and config.get("max_val_batches") is None
        assert metadata["labeled_images"] == 294 and metadata["validation_images"] == 736
        split_hash = file_hash(config["split_file"])
        assert metadata["split_sha256"] == split_hash
        for row in history:
            assert row["train_images"] == 294 and row["optimizer_steps"] == 37 and row["validation"]["images"] == 736
            assert row["peak_allocated_bytes"] > 0
            assert math.isfinite(row["validation"]["loss"]) and math.isfinite(row["last_gradient_norm"])
        expected_best = max(history, key=lambda r:r["validation"]["miou"])
        assert best["epoch"] == expected_best["epoch"] and best["miou"] == expected_best["validation"]["miou"]
        checkpoint = Path(config["checkpoint_dir"])/"best.pt"
        state = torch.load(checkpoint, weights_only=True, map_location="cpu")
        assert state["config"] == config and state["epoch"]+1 == best["epoch"] and state["split_sha256"] == split_hash
        current = {"common":{k:config[k] for k in COMMON}, "sources":{k:metadata["source_sha256"][k] for k in CORE},
                   "parameter_count":metadata["parameter_count"], "split":split_hash,
                   "orders":[r["labeled_order_sha256"] for r in history], "lr":[r["learning_rate"] for r in history],
                   "first_loss":history[0]["train_loss"], "first_validation":history[0]["validation"]["confusion_matrix"]}
        if reference is None: reference = current
        else: assert current == reference, f"Protocol/init/warmup consistency differs: {method}"
        totals = summary["compute_totals"]
        assert totals["student_labeled_forward_batches"] == 2220 and totals["labeled_images"] == 17640
        if method != "supervised":
            assert "teacher" in state
            assert totals["student_strong_forward_batches"] == totals["teacher_weak_forward_batches"] == 2183
            assert totals["teacher_ema_updates"] == 2220 and totals["unlabeled_images"] == 17464
            assert [r["pseudo_labels"]["unsupervised_weight"] for r in history[:6]] == [0.0,0.2,0.4,0.6,0.8,1.0]
        evidence[method] = {"checkpoint_sha256":file_hash(checkpoint), "best_epoch":best["epoch"],
                            "compute_totals":totals, "source_hashes":current["sources"]}
    write_json(args.output, {"status":"passed", "single_seed":True, "checks":["complete_fixed_budget","common_config",
               "critical_source_hashes","labeled_order_every_epoch","learning_rate_trajectory","identical_first_labeled_only_epoch",
               "student_architecture","training_validation_membership","checkpoint_selection","measured_forward_counts","warmup_ramp"],
               "methods":evidence})
    print("Locked comparison verified")


if __name__ == "__main__":
    main()
