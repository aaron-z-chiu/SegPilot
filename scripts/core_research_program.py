"""Finish the locked core comparison sequentially and audit it before further research choices."""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.execution_state import ROOT, STATE, atomic, fresh_activity, refresh

PYTHON=str(ROOT/".venv/Scripts/python.exe")


def run(*arguments):
    subprocess.run([PYTHON,*arguments],cwd=ROOT,check=True)


def wait_existing(identity):
    while True:
        state=refresh(); entry=state["experiments"].get(identity,{})
        if entry.get("status") == "completed": return
        if entry.get("status") == "failed": raise RuntimeError(f"Inspect the failed experiment before resuming: {identity}")
        if not fresh_activity(entry,state.get("updated_utc")): return
        time.sleep(20)


def main():
    for method in ("confidence","naive","threshold"):
        identity=f"experiments/{method}_10_seed42_60ep"
        wait_existing(identity)
        run("scripts/research_runner.py","--config",f"configs/continuation_20261104/{method}_60ep.yaml")
        if method == "confidence":
            target=ROOT/"experiments/continuation_20261104/confidence-protocol-verification.json"
            run("scripts/verify_comparison.py","--methods","supervised","confidence","--output",str(target))
            folder=ROOT/"figures/continuation_20261104/confidence-analysis"
            if not (folder/"summary.json").exists():
                run("scripts/analyze_continuation.py","--methods","supervised","confidence","--output",str(folder))
            print("Confidence comparison complete and verified; proceeding to the locked additional SSL controls",flush=True)
    run("scripts/verify_comparison.py","--output","experiments/continuation_20261104/core-protocol-verification.json")
    folder=ROOT/"figures/continuation_20261104/core-analysis"
    if not (folder/"summary.json").exists(): run("scripts/analyze_continuation.py","--output",str(folder))
    folder=ROOT/"figures/continuation_20261104/core-diagnostics"
    if not (folder/"completed.json").exists(): run("scripts/diagnose_models.py","--phase","all","--output",str(folder))
    run("scripts/report_assets.py")
    state=refresh(); state["core_comparison_status"]="completed and audited"
    state["next_tasks"]=["Inspect core analysis and teacher/class diagnostics; register the next evidence-driven hypothesis",
        "Select bounded annotation-efficiency and principal repeated-seed runs using validation evidence",
        "Run justified threshold/loss/boundary ablations without changing multiple factors together",
        "Freeze final model-selection and test protocol, then evaluate final checkpoints",
        "Update and visually verify the CVPR report, standalone build and submission checklist"]
    atomic(STATE,state)
    print("Core program completed; further experiments require evidence-driven selection",flush=True)


if __name__ == "__main__": main()
