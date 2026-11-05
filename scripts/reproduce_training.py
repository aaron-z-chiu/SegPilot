"""Reproduce the registered training program under new identities, preserving original evidence."""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from scripts.execution_state import ROOT
from scripts.verify_comparison import CORE
from src.utils.runtime import file_hash, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Unique alphanumeric namespace for new outputs")
    parser.add_argument("--execute", action="store_true", help="Actually train; default only checks and displays the plan")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.name):
        raise ValueError("Use a short alphanumeric name with optional underscores/hyphens")
    source_plan = ROOT / "experiments/research_completion_20261104/followup-plan.json"
    plan = json.loads(source_plan.read_text())
    assert len(plan.get("repeated_seed_jobs", [])) == 4, "Finish principal variant selection before reproducing its fixed study"
    originals = [ROOT / f"configs/continuation_20261104/{m}_60ep.yaml" for m in ("supervised", "confidence", "naive", "threshold")]
    originals += [ROOT / job["config"] for job in plan["planned_jobs"] + plan["repeated_seed_jobs"] + plan.get("additional_control_jobs", [])]
    assert len(originals) == plan.get("expected_full_runs",14)
    reference = json.loads((ROOT / "experiments/supervised_10_seed42_60ep/metadata.json").read_text())
    assert all(file_hash(ROOT / key) == reference["source_sha256"][key] for key in CORE), "Numerical source changed from the registered study"
    config_root = ROOT / "configs/reproductions" / args.name
    run_root = ROOT / "experiments/reproductions" / args.name
    jobs = []
    for original in originals:
        before = yaml.safe_load(original.read_text())
        identity = f"{args.name}__{Path(before['run_dir']).name}"
        after = dict(before, run_dir=f"experiments/reproductions/{args.name}/{identity}",
                     checkpoint_dir=f"checkpoints/reproductions/{args.name}/{identity}")
        assert {k for k in after if after[k] != before[k]} == {"run_dir", "checkpoint_dir"}
        target = config_root / f"{identity}.yaml"
        if target.exists():
            assert yaml.safe_load(target.read_text()) == after, "Existing reproduction configuration differs"
        jobs.append({"source_config": str(original.relative_to(ROOT)), "source_config_sha256": file_hash(original),
                     "config_path": str(target.relative_to(ROOT)), "config": after})
    manifest = {"status": "training_plan", "name": args.name, "source_plan_sha256": file_hash(source_plan),
                "official_test_accessed": False, "selection": "Original fixed settings; no new variant selection",
                "only_config_changes": ["run_dir", "checkpoint_dir"], "jobs": jobs}
    if not args.execute:
        print(json.dumps({"dry_run": True, "runs": len(jobs), "source_checks": "passed", "output_root": str(run_root),
                          "command_to_train": f".\\.venv\\Scripts\\python.exe scripts/reproduce_training.py --name {args.name} --execute"}, indent=2))
        return
    config_root.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        target = ROOT / job["config_path"]
        if not target.exists():
            target.write_text(yaml.safe_dump(job["config"]), encoding="utf-8")
    manifest_path = run_root / "reproduction-plan.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        assert previous["jobs"] == manifest["jobs"] and previous["source_plan_sha256"] == manifest["source_plan_sha256"]
    else:
        write_json(manifest_path, manifest)
    comparisons = []
    for job in jobs:
        subprocess.run([str(ROOT / ".venv/Scripts/python.exe"), "scripts/research_runner.py", "--config", job["config_path"]], cwd=ROOT, check=True)
        config = job["config"]
        measured = json.loads((ROOT / config["run_dir"] / "best-validation.json").read_text())
        original_config = yaml.safe_load((ROOT / job["source_config"]).read_text())
        original_best = json.loads((ROOT / original_config["run_dir"] / "best-validation.json").read_text())
        comparisons.append({"run": config["run_dir"], "method": config["method"], "seed": config["seed"], "budget": config["budget"],
                            "original_miou": original_best["miou"], "reproduced_miou": measured["miou"],
                            "difference": measured["miou"] - original_best["miou"]})
    write_json(run_root / "validation-comparison.json", {"status": "completed", "independent_retraining": True,
               "official_test_accessed": False, "runs": comparisons,
               "note": "Checkpoint file hashes include saved execution state; compare predictions/metrics rather than requiring byte-identical checkpoint archives across retraining."})
    print(f"All {len(jobs)} isolated reproduction runs completed; original evidence and final test selection unchanged")


if __name__ == "__main__":
    main()
