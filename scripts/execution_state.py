"""Durable experiment ledger and recovery instructions, independent of chat history."""
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yaml

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "execution_state.json"


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def atomic(path, value):
    temp = path.with_suffix(path.suffix+f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(path)


def process_alive(pid):
    # Never use os.kill(pid, 0) on Windows: it is not a portable read-only check.
    if sys.platform != "win32": return None
    import ctypes
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = kernel.OpenProcess(0x1000,False,pid)
    if not handle: return False
    code = ctypes.c_ulong()
    ok = kernel.GetExitCodeProcess(ctypes.c_void_p(handle),ctypes.byref(code))
    kernel.CloseHandle(ctypes.c_void_p(handle))
    return bool(ok and code.value == 259)


def fresh_activity(entry, updated_utc=None):
    """Conservative file/heartbeat check; sandbox PID visibility is unreliable."""
    now=datetime.now(timezone.utc).timestamp()
    times=[]
    # A ledger refresh is not a worker heartbeat; never let polling renew a stale lease.
    for stamp in (entry.get("heartbeat_utc"),):
        if stamp:
            try: times.append(datetime.fromisoformat(stamp).timestamp())
            except ValueError: pass
    history=entry.get("history_path")
    if history and (ROOT/history).exists(): times.append((ROOT/history).stat().st_mtime)
    return bool(times and now-max(times)<180)


def refresh(active=None, pid=None, failed=None):
    previous = read(STATE,{"experiments":{},"next_tasks":[]})
    configs = {}
    # Historical smoke records are included, but are explicitly separated from research runs.
    for file in [*ROOT.glob("experiments/**/config.yaml"), *ROOT.glob("configs/continuation_20261104/*60ep.yaml"), *ROOT.glob("configs/research_completion_20261104/*.yaml")]:
        config = yaml.safe_load(file.read_text())
        if not isinstance(config,dict) or "run_dir" not in config: continue
        run = Path(config["run_dir"])
        if not run.is_absolute(): run = ROOT/run
        identity = run.relative_to(ROOT).as_posix()
        configs[identity] = (file,config,run)
    experiments = {}
    for identity,(file,config,run) in sorted(configs.items()):
        history = read(run/"history.json",[])
        summary = read(run/"training-summary.json",{})
        checkpoint_dir = Path(config["checkpoint_dir"])
        if not checkpoint_dir.is_absolute(): checkpoint_dir = ROOT/checkpoint_dir
        last = checkpoint_dir/"last.pt"
        prior = previous["experiments"].get(identity,{})
        status = "pending"
        if history or last.exists(): status = "interrupted"
        if summary.get("status") == "completed" and len(history) == summary.get("epochs_completed"):
            status = "completed"
        if status != "completed" and prior.get("status") == "failed": status = "failed"
        stored_pid = pid if identity == active else prior.get("pid")
        if status not in ("completed","failed") and fresh_activity(prior,previous.get("updated_utc")): status = "running"
        if identity == active: status = "running"
        if identity == failed: status = "failed"
        checkpoint_audit=ROOT/"experiments/research_completion_20261104/checkpoint-audits"/f"{run.name}.json"
        experiments[identity] = {"id":identity,"config_path":str(file.relative_to(ROOT)),"config":config,
             "method":config["method"],"seed":config["seed"],"budget":config["budget"],"status":status,
             "pid":stored_pid,"development_smoke":config.get("development_smoke",False),
             "heartbeat_utc":datetime.now(timezone.utc).isoformat() if identity == active else prior.get("heartbeat_utc"),
             "epochs_completed":len(history),"epochs_planned":config["epochs"],
             "latest_checkpoint":str(last.relative_to(ROOT)) if last.exists() else None,
             "best_checkpoint":str((checkpoint_dir/"best.pt").relative_to(ROOT)) if (checkpoint_dir/"best.pt").exists() else None,
             "best_validation":read(run/"best-validation.json"),"summary_path":str((run/"training-summary.json").relative_to(ROOT)) if summary else None,
             "validation_status":"checkpoint integrity audit passed" if checkpoint_audit.exists() else ("training_complete; post-hoc audit required" if status == "completed" else "not completed"),
             "checkpoint_audit":str(checkpoint_audit.relative_to(ROOT)) if checkpoint_audit.exists() else None,
             "result_paths":{"best_validation":str((run/"best-validation.json").relative_to(ROOT)) if (run/"best-validation.json").exists() else None,
                             "final_test":f"results/final/{run.name}/test.json" if (ROOT/f"results/final/{run.name}/test.json").exists() else None},
             "history_path":str((run/"history.json").relative_to(ROOT)) if history else None,
             "last_observed_epoch":history[-1]["epoch"] if history else None}
    result = {**previous,"updated_utc":datetime.now(timezone.utc).isoformat(),"report_authorized":True,
              "report_entrypoint":"Report/main.tex","report_build_status":previous.get("report_build_status","not built"),
              "experiments":experiments,"next_tasks":previous.get("next_tasks") or [
                  "Analyze the completed fresh 60-epoch supervised reference and fixed examples",
                  "Complete confidence, naive and threshold 10%-seed42 runs under locked protocol",
                  "Use actual diagnostics to select small informative ablations and annotation-efficiency comparisons",
                  "Repeat principal comparisons with seeds 43 and 44 where feasible",
                  "Freeze final selections before official test evaluation",
                  "Generate report-local vector PDF figures/tables and write existing CVPR main.tex",
                  "Compile/render/inspect report and compile a standalone copy",
                  "Verify original artifact inventory and prepare submission checklist"]}
    quality=read(ROOT/"experiments/research_completion_20261104/report-final-quality-verification.json",{})
    evaluation=read(ROOT/"results/final/evaluation-completed.json",{})
    pdf=ROOT/"Report/main.pdf"
    if (quality.get("status") == "passed" and evaluation.get("status") == "completed"
            and pdf.exists() and quality.get("report_pdf_sha256") == hashlib.sha256(pdf.read_bytes()).hexdigest()):
        result.update(overall_status="technical_complete_pending_student_review",
            expected_full_runs=15, followup_status="completed; all fifteen full runs audited",
            objective_control_status="completed; matched supervised control reported",
            final_evaluation_status="completed; all fifteen frozen selections unchanged",
            report_build_status=f"Final CVPR report compiled; {quality['pages']} pages visually verified; standalone-copy build passed",
            final_quality_proof="experiments/research_completion_20261104/report-final-quality-verification.json",
            next_tasks=["Students review the complete manuscript and confirm supplied equal-contribution authorship",
                        "Confirm course submission format and package the documented deliverables; include weights only if required"])
        atomic(STATE,result)
        lines=["# SegPilot handoff", "", "Updated UTC: "+result["updated_utc"], "",
            "Technical work is complete. No training, evaluation, or report engineering remains pending in the registered study.", "",
            "- Fifteen full 60-epoch runs completed; all selected validation metrics reproduced exactly.",
            "- All fifteen students evaluated on 3,669 official test images after the frozen manifest.",
            "- Primary test mIoU: confidence 0.618570 +/- 0.007146; supervision 0.617008 +/- 0.006952 (three training seeds, sample SD). Two paired gaps are negative; stable superiority is not established.",
            "- Matched uncertain-CE x2 control: supervised test mIoU 0.630983, confidence 0.633535 (one seed). Most recipe gain is available from labeled reweighting.",
            f"- {result['report_build_status']}.",
            "- Latest tests, environment, frozen selection, original-artifact preservation, fonts and vector-figure checks are bound in the final quality proof.", "",
            "## Student review and submission", ""]
        lines += [f"{i+1}. {task}" for i,task in enumerate(result["next_tasks"])]
        lines += ["", "## Evidence and reproduction", "",
            "- Read README.md, SUBMISSION_CHECKLIST.md and Report/BUILD.md for reproduction and packaging.",
            "- Results: results/final/summary.json; frozen selection: results/final/frozen_evaluation_manifest.json.",
            "- Quality proof: "+result["final_quality_proof"]+".",
            "- The historical log is retained in PROGRESS.md and docs/RESEARCH_LOG.md. Earlier pending statements describe their recorded stage.",
            "- Reproductions use scripts/reproduce_training.py with a new namespace; do not rerun controllers to finish this already completed study.",
            "- Preserve original records, checkpoints and supplied authors. Do not tune against final test outcomes, replace the environment, or change drivers."]
        (ROOT/"CONTINUE.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
        return result
    atomic(STATE,result)
    lines = ["# Continue SegPilot", "", "Updated UTC: "+result["updated_utc"], "",
             "The latest user instructions authorize Report/ editing and require the existing Report/main.tex, standalone CVPR compilation, and evidence-based research completion.", "",
             "## Current experiments", ""]
    for entry in experiments.values():
        if entry["development_smoke"]: continue
        lines.append(f"- {entry['id']}: {entry['status']}, {entry['epochs_completed']}/{entry['epochs_planned']} epochs; config `{entry['config_path']}`.")
        if entry["status"] in ("interrupted","failed") and entry["latest_checkpoint"]:
            lines.append(f"  Resume: `.\\.venv\\Scripts\\python.exe scripts/research_runner.py --config {entry['config_path']}` (automatically restores last checkpoint).")
    lines += ["", "## Verified findings", "", "- Data audit passed on all 3,680 trainval pairs; see docs/DATA_AUDIT_20261104.md.",
              "- Original 20-epoch baseline is preserved (val mIoU 0.502731). Fresh 60-epoch reference reached 0.599592 at epoch 56; this uses a different scheduler horizon.",
              "- Instrumented EMA resume is exact; validation loss, memory and compute counts are logged."]
    for method in ("supervised", "naive", "threshold", "confidence"):
        entry=experiments.get(f"experiments/{method}_10_seed42_60ep",{})
        if entry.get("status") == "completed":
            best=entry["best_validation"]
            lines.append(f"- Core {method}, seed42: best validation mIoU {best['miou']:.9f}, Dice {best['dice']:.9f}, Boundary F1 {best['boundary_f1']:.9f} at epoch {best['epoch']}. Single-seed rankings do not establish reliability.")
    plan=read(ROOT/"experiments/research_completion_20261104/followup-plan.json",{})
    if plan:
        lines.append(f"- Registered budget-study SSL: {plan['annotation_efficiency_ssl']}; principal confidence variant: {plan.get('principal_confidence_variant','selection pending completed ablations')}.")
    lines += ["", "## Next useful tasks", ""] + [f"{i+1}. {task}" for i,task in enumerate(result["next_tasks"])]
    lines += ["", "## Exact recovery commands", "",
              "Use these from the project root only after confirming the existing controller is no longer progressing; do not duplicate a healthy background controller. Run locks reject simultaneous work on an experiment.", "",
              "```powershell", ".\\.venv\\Scripts\\python.exe scripts/execution_state.py",
              ".\\.venv\\Scripts\\python.exe scripts/core_research_program.py",
              ".\\.venv\\Scripts\\python.exe scripts/followup_research_program.py",
              ".\\.venv\\Scripts\\python.exe scripts/objective_control_program.py", "```", "",
              "The first controller completes and audits the four core controls; the second resumes the bounded follow-up, then stops before test access. If all research runs are already complete, inspect final analysis and the next-task list instead of repeating the controllers.",
              "", f"After all {plan.get('expected_full_runs',14)} registered full runs complete, execute missing steps only (completed diagnostic folders are protected):", "", "```powershell",
              ".\\.venv\\Scripts\\python.exe scripts/audit_final_protocol.py --output experiments/research_completion_20261104/final-protocol-verification.json",
              ".\\.venv\\Scripts\\python.exe scripts/verify_reloaded_validation.py --output results/research_completion_20261104/reloaded-validation",
              ".\\.venv\\Scripts\\python.exe scripts/diagnose_models.py --phase ablations --output figures/research_completion_20261104/ablation-validation-diagnostics",
              ".\\.venv\\Scripts\\python.exe scripts/report_diagnostics.py --diagnostics figures/research_completion_20261104/ablation-validation-diagnostics --prefix ablation_teacher",
              ".\\.venv\\Scripts\\python.exe scripts/final_evaluation.py freeze",
              ".\\.venv\\Scripts\\python.exe scripts/final_evaluation.py evaluate",
              ".\\.venv\\Scripts\\python.exe scripts/final_evaluation.py summarize", "```",
              "", "## Report and precautions", "", "- Report build: "+result["report_build_status"],
              "- Preserve supplied authors and CVPR style. Do not invent individual contribution activities.",
              "- Do not reinstall the research environment or change drivers. Use .venv and the 12 GB laptop GPU.",
              "- Do not overwrite old experimental artifacts or silently restart a partial run.",
              "- Use validation for development. Original test result is historical; final model-selection protocol must be frozen before new official-test evaluation.",
              "- execution_state.json is authoritative for observed file state; inspect live logs/checkpoints before resuming."]
    (ROOT/"CONTINUE.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--active"); parser.add_argument("--pid",type=int)
    args=parser.parse_args(); state=refresh(args.active,args.pid)
    print(json.dumps({"updated_utc":state["updated_utc"],"research_status":{key:value["status"] for key,value in state["experiments"].items() if not value["development_smoke"]}},indent=2))
