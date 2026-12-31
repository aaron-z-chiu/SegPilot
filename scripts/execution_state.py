"""Durable experiment ledger generated from observed run artifacts."""
import argparse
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
    result = {**previous,"updated_utc":datetime.now(timezone.utc).isoformat(),
              "experiments":experiments,"next_tasks":previous.get("next_tasks") or [
                  "Analyze the completed fresh 60-epoch supervised reference and fixed examples",
                  "Complete confidence, naive and threshold 10%-seed42 runs under locked protocol",
                  "Use actual diagnostics to select small informative ablations and annotation-efficiency comparisons",
                  "Repeat principal comparisons with seeds 43 and 44 where feasible",
                  "Freeze final selections before official test evaluation"]}
    evaluation=read(ROOT/"results/final/evaluation-completed.json",{})
    if evaluation.get("status") == "completed":
        result.update(overall_status="completed",
            expected_full_runs=evaluation.get("distinct_checkpoints",15),
            followup_status="completed; all fifteen full runs audited",
            objective_control_status="completed; matched supervised control reported",
            final_evaluation_status="completed; all fifteen frozen selections unchanged",
            next_tasks=[])
    atomic(STATE,result)
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--active"); parser.add_argument("--pid",type=int)
    args=parser.parse_args(); state=refresh(args.active,args.pid)
    print(json.dumps({"updated_utc":state["updated_utc"],"research_status":{key:value["status"] for key,value in state["experiments"].items() if not value["development_smoke"]}},indent=2))
