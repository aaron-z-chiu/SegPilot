"""Audit all executed full runs against the bounded, validation-registered research plan."""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.summarize_research import collect
from scripts.verify_comparison import CORE, COMMON
from src.utils.runtime import file_hash, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--partial", action="store_true", help="Audit completed runs during development; insufficient for test freeze")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    plan = json.loads((root / "experiments/research_completion_20261104/followup-plan.json").read_text())
    records = collect()
    expected_runs = plan.get("expected_full_runs", 14)
    if not args.partial:
        assert len(records) == expected_runs, "Complete every registered full training run"
    reference = next(r for r in records if r["method"] == "supervised" and r["seed"] == 42 and r["budget"] == 10)
    reference_meta = json.loads((root / reference["run"] / "metadata.json").read_text())
    assert all(file_hash(root / k) == reference_meta["source_sha256"][k] for k in CORE)
    fixed = [key for key in COMMON if key not in ("budget", "seed", "boundary_weight")]
    evidence = {}
    for record in records:
        config, history = record["config"], record["history"]
        meta = json.loads((root / record["run"] / "metadata.json").read_text())
        summary = json.loads((root / record["run"] / "training-summary.json").read_text())
        assert all(config[k] == reference["config"][k] for k in fixed)
        assert all(meta["source_sha256"][k] == reference_meta["source_sha256"][k] for k in CORE)
        assert record["split_sha256"] == reference["split_sha256"]
        assert config.get("max_train_batches") is None and config.get("max_val_batches") is None
        assert not config.get("development_smoke", False) and len(history) == 60
        labeled = {5: 147, 10: 294, 20: 588}[record["budget"]]
        steps = math.ceil(labeled / config["batch_size"])
        assert meta["labeled_images"] == labeled and meta["validation_images"] == 736
        assert record["optimizer_steps"] == 60 * steps
        assert all(h["train_images"] == labeled and h["optimizer_steps"] == steps and h["validation"]["images"] == 736 for h in history)
        best = max(history, key=lambda h: h["validation"]["miou"])
        assert record["best_epoch"] == best["epoch"] and record["miou"] == best["validation"]["miou"]
        expected_threshold = 0.6 if record["variant"] == "tau06" else 0.8
        expected_band = 2.0 if record["variant"] == "band2" else 1.0
        assert config.get("confidence_threshold", 0.8) == expected_threshold and config["boundary_weight"] == expected_band
        totals = summary["compute_totals"]
        assert totals["labeled_images"] == 60 * labeled and totals["student_labeled_forward_batches"] == 60 * steps
        if record["method"] != "supervised":
            core_ssl = next(r for r in records if r["method"] == record["method"] and r["seed"] == 42 and r["budget"] == 10 and r["variant"] == "default")
            for key in ("ema_decay", "confidence_gamma", "unsupervised_weight", "warmup_epochs", "ramp_epochs"):
                assert config.get(key) == core_ssl["config"].get(key), f"Unregistered SSL factor: {key}"
            assert totals["student_strong_forward_batches"] == totals["teacher_weak_forward_batches"] == 59 * steps
            assert totals["teacher_ema_updates"] == 60 * steps
            assert totals["unlabeled_images"] == 59 * steps * 8
        else:
            assert all(totals[k] == 0 for k in ("student_strong_forward_batches", "teacher_weak_forward_batches", "teacher_ema_updates", "unlabeled_images"))
        matched = [r for r in records if r["budget"] == record["budget"] and r["seed"] == record["seed"]]
        assert all([h["labeled_order_sha256"] for h in r["history"]] == [h["labeled_order_sha256"] for h in history] for r in matched)
        assert all([h["learning_rate"] for h in r["history"]] == [h["learning_rate"] for h in history] for r in matched)
        # Reweighting CE changes epoch-one loss; all other factors retain an identical labeled warmup.
        same_objective = [r for r in matched if r["config"]["boundary_weight"] == expected_band]
        assert all(r["history"][0]["train_loss"] == history[0]["train_loss"] for r in same_objective)
        assert all(r["history"][0]["validation"]["confusion_matrix"] == history[0]["validation"]["confusion_matrix"] for r in same_objective)
        audit = root / "experiments/research_completion_20261104/checkpoint-audits" / (Path(record["run"]).name + ".json")
        proof = json.loads(audit.read_text())
        assert proof["status"] == "passed" and proof["checkpoint_sha256"]["best"] == record["checkpoint_sha256"]
        evidence[record["run"]] = {k: record[k] for k in ("method", "variant", "budget", "seed", "optimizer_steps", "best_epoch", "checkpoint_sha256")}
    if not args.partial:
        for method, variant in (("supervised", "default"), ("confidence", plan["principal_confidence_variant"])):
            principal = [r for r in records if (r["method"], r["variant"], r["budget"]) == (method, variant, 10)]
            assert {r["seed"] for r in principal} == {42, 43, 44}
            assert all(r["config"]["boundary_weight"] == 1.0 for r in principal), "Principal methods must share the supervised objective"
            assert len({r["history"][0]["labeled_order_sha256"] for r in principal}) == 3
    checks = ["complete_executed_runs", "frozen_core_sources", "shared_split_and_settings", "matched_labeled_orders_and_learning_rates", "only_registered_threshold_and_band_changes", "fixed_updates_per_budget", "compute_counts", "validation_checkpoint_selection", "audited_finite_checkpoints"]
    if not args.partial:
        checks += ["all_registered_runs_complete", "three_independent_training_seeds"]
    write_json(args.output, {"status": "passed", "scope": "partial" if args.partial else "full", "runs_verified": len(records), "checks": checks, "runs": evidence, "source_sha256": file_hash(__file__)})
    print(f"{len(records)} runs passed the {'development' if args.partial else 'final'} controlled-protocol audit")


if __name__ == "__main__":
    main()
