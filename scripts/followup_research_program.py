"""Execute only the bounded evidence-registered follow-up after the core comparison audit."""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.execution_state import ROOT, STATE, atomic, refresh

PYTHON=str(ROOT/".venv/Scripts/python.exe")
PLAN=ROOT/"experiments/research_completion_20261104/followup-plan.json"


def run(*args): subprocess.run([PYTHON,*args],cwd=ROOT,check=True)


def jobs(entries):
    for entry in entries:
        print(f"Scientific question: {entry['question']}",flush=True)
        run("scripts/research_runner.py","--config",entry["config"])


def main():
    core=ROOT/"figures/continuation_20261104/core-diagnostics/completed.json"
    audit=ROOT/"experiments/continuation_20261104/core-protocol-verification.json"
    while not (core.exists() and audit.exists()): time.sleep(30)
    assert json.loads(audit.read_text())["status"] == "passed"
    run("scripts/plan_followup.py")
    jobs(json.loads(PLAN.read_text())["planned_jobs"])
    # New seed jobs are generated only after the bounded ablations have actual outcomes.
    run("scripts/plan_followup.py","--repeated-seeds")
    jobs(json.loads(PLAN.read_text())["repeated_seed_jobs"])
    folder=ROOT/"results/research_completion_20261104/full-validation-analysis"
    if not (folder/"summary.json").exists(): run("scripts/summarize_research.py","--final","--output",str(folder))
    folder=ROOT/"figures/research_completion_20261104/final-validation-diagnostics"
    if not (folder/"completed.json").exists(): run("scripts/diagnose_models.py","--phase","final","--output",str(folder))
    run("scripts/report_qualitative.py","--diagnostics",str(folder),"--prefix","principal_qualitative")
    state=refresh(); state["followup_status"]="completed; final-test freeze and manuscript audit pending"
    state["next_tasks"]=["Inspect full validation analysis, ablation outcomes, seed variability and teacher diagnostics",
        "Freeze the final selection/evaluation manifest before any new official-test evaluation",
        "Evaluate only the frozen checkpoints and generate audited report tables",
        "Update complete research narrative and all report-local assets; compile/render/inspect latest PDF",
        "Repeat standalone-copy build, verify original artifact inventory and finalize submission checklist"]
    atomic(STATE,state)
    print("Bounded follow-up completed; final test has NOT been accessed",flush=True)


if __name__ == "__main__": main()
