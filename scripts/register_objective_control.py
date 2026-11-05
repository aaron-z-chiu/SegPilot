"""Register the single evidence-driven supervised reweighting control after H4."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml
from scripts.execution_state import ROOT, refresh
from src.utils.runtime import write_json


def main():
    path = ROOT / "experiments/research_completion_20261104/followup-plan.json"
    plan = json.loads(path.read_text())
    if plan.get("additional_control_jobs"):
        print("H7 already registered; preserve its original identity")
        return
    measured = json.loads((ROOT / "experiments/confidence_band2_10_seed42_60ep/best-validation.json").read_text())
    baseline = json.loads((ROOT / "experiments/confidence_10_seed42_60ep/best-validation.json").read_text())
    assert measured["miou"] > baseline["miou"] + 0.01
    assert not (ROOT / "results/final/frozen_evaluation_manifest.json").exists()
    config = yaml.safe_load((ROOT / "configs/continuation_20261104/supervised_60ep.yaml").read_text())
    name = "supervised_band2_10_seed42_60ep"
    config.update(boundary_weight=2.0, variant="band2", study="objective_control",
                  run_dir=f"experiments/{name}", checkpoint_dir=f"checkpoints/{name}")
    target = ROOT / f"configs/research_completion_20261104/{name}.yaml"
    if target.exists():
        assert yaml.safe_load(target.read_text()) == config
    else:
        target.write_text(yaml.safe_dump(config), encoding="utf-8")
    plan["additional_control_jobs"] = [{"config": str(target.relative_to(ROOT)).replace("\\", "/"),
            "question": "H7: does the labeled CE reweighting gain also occur without unlabeled learning?"}]
    plan["expected_full_runs"] = 15
    plan["scope_extensions"] = [{"registered_utc": datetime.now(timezone.utc).isoformat(),
            "observed_validation_miou_gain": measured["miou"] - baseline["miou"],
            "hypothesis": "Labeled objective reweighting may explain the gain without an SSL-specific contribution",
            "control": "One supervised CE weight2 run; all other factors fixed; no primary selection change",
            "expected_extra_training_minutes": 21, "official_test_accessed": False}]
    plan["final_test_scope"] = "All fifteen trained checkpoints, frozen before evaluation; principal default-confidence comparison remains unchanged"
    write_json(path, plan)
    refresh()
    print("Registered H7: one matched supervised control; total bounded full runs = 15")


if __name__ == "__main__":
    main()
