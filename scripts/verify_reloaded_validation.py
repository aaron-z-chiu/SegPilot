"""Re-evaluate every registered best checkpoint on validation before final test freeze."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.execution_state import ROOT
from scripts.research_runner import RunLock
from scripts.summarize_research import collect
from src.utils.runtime import file_hash, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=True)
    records = collect()
    plan=json.loads((ROOT/"experiments/research_completion_20261104/followup-plan.json").read_text())
    assert len(records) == plan.get("expected_full_runs",14), "Finish all registered training before its final reload audit"
    evidence = {}
    with RunLock("GLOBAL_GPU_TRAINING", wait=True):
        for record in records:
            name = Path(record["run"]).name
            target = output / f"{name}.json"
            checkpoint = ROOT / record["config"]["checkpoint_dir"] / "best.pt"
            if not target.exists():
                result = subprocess.run([str(ROOT / ".venv/Scripts/python.exe"), "-m", "src.evaluation.evaluate",
                                         "--checkpoint", str(checkpoint), "--split", "val", "--output", str(target)],
                                        cwd=ROOT, capture_output=True, text=True)
                if result.returncode:
                    raise RuntimeError(result.stdout + result.stderr)
            result = json.loads(target.read_text())
            assert result["checkpoint_sha256"] == file_hash(checkpoint) == record["checkpoint_sha256"]
            expected = next(h["validation"] for h in record["history"] if h["epoch"] == record["best_epoch"])
            for key in ("miou", "dice", "boundary_f1", "per_class_iou", "confusion_matrix", "boundary_counts", "loss", "images", "pixels"):
                assert result[key] == expected[key], f"Reloaded validation differs: {name}/{key}"
            evidence[name] = {"status": "passed", "checkpoint_sha256": record["checkpoint_sha256"],
                              "epoch": record["best_epoch"], "miou": result["miou"], "result": str(target.relative_to(ROOT))}
            print(f"Exact reloaded validation passed: {name}", flush=True)
    write_json(output / "verification.json", {"status": "passed", "split": "val", "test_data_accessed": False,
               "runs_verified": len(evidence), "runs": evidence, "source_sha256": file_hash(__file__)})


if __name__ == "__main__":
    main()
