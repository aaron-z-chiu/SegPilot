"""Run one research experiment sequentially with durable status and automatic exact resume."""
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import yaml

from scripts.execution_state import ROOT, refresh
from src.utils.runtime import file_hash, write_json


def validate_completed(config,run):
    """A completion marker alone is not proof of a valid resumable/evaluable checkpoint."""
    torch.set_num_threads(4)
    summary=json.loads((run/"training-summary.json").read_text())
    folder=Path(config["checkpoint_dir"])
    states={name:torch.load(folder/f"{name}.pt",weights_only=True,map_location="cpu") for name in ("last","best")}
    split=file_hash(config["split_file"])
    for name,state in states.items():
        assert state["config"] == config and state["split_sha256"] == split
        assert all(torch.isfinite(value).all().item() for value in state["model"].values())
        if config["method"] != "supervised":
            assert all(torch.isfinite(value).all().item() for value in state["teacher"].values())
    assert len(states["last"]["history"]) == summary["epochs_completed"]
    best=json.loads((run/"best-validation.json").read_text())
    assert states["best"]["epoch"]+1 == best["epoch"]
    assert states["best"]["history"][-1]["validation"]["miou"] == best["miou"]
    proof={"status":"passed","config":config,"split_sha256":split,
           "checkpoint_sha256":{name:file_hash(folder/f"{name}.pt") for name in states},
           "checks":["weights_only_load","config_compatibility","split_integrity","finite_student_teacher","history_completion","best_selection"]}
    path=ROOT/"experiments/research_completion_20261104/checkpoint-audits"/f"{run.name}.json"
    if path.exists(): assert json.loads(path.read_text()) == proof,"Previously audited completed artifacts changed"
    else: write_json(path,proof)


class RunLock:
    """OS-enforced one-byte lock, released even if the owner process exits unexpectedly."""
    def __init__(self, identity, wait=False):
        self.path=ROOT/"experiments/research_completion_20261104/locks"/(identity.replace("/","_")+".lock")
        self.wait=wait
    def __enter__(self):
        import msvcrt
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.stream=self.path.open("a+b")
        if self.path.stat().st_size == 0: self.stream.write(b"0"); self.stream.flush()
        self.stream.seek(0)
        while True:
            try:
                msvcrt.locking(self.stream.fileno(),msvcrt.LK_NBLCK,1)
                break
            except OSError:
                if self.wait:
                    time.sleep(20)
                    self.stream.seek(0)
                    continue
                self.stream.close()
                raise RuntimeError("Another research runner holds this experiment lock; do not start a duplicate")
        return self
    def __exit__(self,*_):
        import msvcrt
        self.stream.seek(0); msvcrt.locking(self.stream.fileno(),msvcrt.LK_UNLCK,1); self.stream.close()


def execute(args):
    config=yaml.safe_load(Path(args.config).read_text())
    run=Path(config["run_dir"]).resolve(); identity=run.relative_to(ROOT).as_posix()
    checkpoint=Path(config["checkpoint_dir"])/"last.pt"
    summary_path=run/"training-summary.json"
    if summary_path.exists() and json.loads(summary_path.read_text())["status"] == "completed":
        validate_completed(config,run)
        refresh(); print(f"Already completed and checkpoint-validated: {identity}"); return
    command=[str(ROOT/".venv/Scripts/python.exe"),"-m","src.training.train","--config",str(Path(args.config).resolve())]
    if checkpoint.exists():
        state=torch.load(checkpoint,weights_only=True,map_location="cpu")
        if state["config"] != config or state["split_sha256"] != file_hash(config["split_file"]):
            raise ValueError("Existing checkpoint configuration/split is incompatible; do not silently restart")
        command += ["--resume",str(checkpoint.resolve())]
    logs=ROOT/"experiments/research_completion_20261104/logs"; logs.mkdir(parents=True,exist_ok=True)
    log=logs/f"{run.name}.log"
    with log.open("a",encoding="utf-8") as stream:
        stream.write(f"\nSession {datetime.now(timezone.utc).isoformat()} | {'resume' if checkpoint.exists() else 'fresh'}\n"); stream.flush()
        child=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        refresh(identity,child.pid)
        print(f"Running {identity}; PID {child.pid}; log {log}",flush=True)
        while child.poll() is None:
            time.sleep(20)
            refresh(identity,child.pid)
        code=child.returncode
    refresh(failed=identity if code else None)
    if code: raise SystemExit(code)
    if not summary_path.exists() or json.loads(summary_path.read_text())["status"] != "completed":
        raise RuntimeError("Process exited without a completed training summary")
    validate_completed(config,run)
    print(f"Completed and checkpoint-validated: {identity}",flush=True)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",required=True); args=parser.parse_args()
    config=yaml.safe_load(Path(args.config).read_text())
    identity=Path(config["run_dir"]).resolve().relative_to(ROOT).as_posix()
    with RunLock(identity):
        summary=Path(config["run_dir"])/"training-summary.json"
        if summary.exists() and json.loads(summary.read_text()).get("status") == "completed": execute(args)
        else:
            with RunLock("GLOBAL_GPU_TRAINING",wait=True): execute(args)


if __name__ == "__main__": main()
