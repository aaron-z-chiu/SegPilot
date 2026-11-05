"""Run the single H7 control after principal repeats; audit all data before test freeze."""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.execution_state import ROOT, STATE, atomic, refresh

PYTHON = str(ROOT / ".venv/Scripts/python.exe")


def run(*args):
    subprocess.run([PYTHON, *args], cwd=ROOT, check=True)


def main():
    marker = ROOT / "figures/research_completion_20261104/final-validation-diagnostics/completed.json"
    while not marker.exists():
        time.sleep(30)
    plan = json.loads((ROOT / "experiments/research_completion_20261104/followup-plan.json").read_text())
    for job in plan["additional_control_jobs"]:
        print(job["question"], flush=True)
        run("scripts/research_runner.py", "--config", job["config"])
    analysis = ROOT / "results/research_completion_20261104/full-validation-analysis-with-objective-control"
    if not (analysis / "summary.json").exists():
        run("scripts/summarize_research.py", "--final", "--output", str(analysis))
    run("scripts/audit_final_protocol.py", "--output", "experiments/research_completion_20261104/final-protocol-verification.json")
    run("scripts/verify_reloaded_validation.py", "--output", "results/research_completion_20261104/reloaded-validation")
    diagnostics = ROOT / "figures/research_completion_20261104/ablation-validation-diagnostics"
    if not (diagnostics / "completed.json").exists():
        run("scripts/diagnose_models.py", "--phase", "ablations", "--output", str(diagnostics))
    run("scripts/report_diagnostics.py", "--diagnostics", str(diagnostics), "--prefix", "ablation_teacher")
    run("scripts/report_qualitative.py", "--diagnostics", str(diagnostics), "--prefix", "ablation_qualitative", "--main-methods", "default", "band2")
    state = refresh()
    state["objective_control_status"] = "completed; all fifteen protocols/checkpoints/reloaded validation audited"
    state["next_tasks"] = ["Inspect H7 objective control, full fifteen-run analysis, seed variability and ablation teacher diagnostics",
        "Freeze all fifteen checkpoints before any official-test access; evaluate and summarize the unchanged manifest",
        "Finish the evidence-based CVPR manuscript and report-local assets; compile/render/inspect every final page",
        "Repeat standalone-copy compilation, verify original artifacts, and finalize submission documents"]
    atomic(STATE, state)
    print("All fifteen training/validation runs and pre-test audits complete; official test has NOT been accessed", flush=True)


if __name__ == "__main__":
    main()
