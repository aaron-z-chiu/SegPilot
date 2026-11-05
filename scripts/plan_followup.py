"""Register a bounded follow-up from completed validation evidence, without test selection."""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import yaml
from scripts.execution_state import ROOT, refresh
from src.utils.runtime import write_json

PLAN=ROOT/"experiments/research_completion_20261104/followup-plan.json"
CONFIGS=ROOT/"configs/research_completion_20261104"


def read(path): return json.loads(Path(path).read_text())


def save_config(name,config):
    path=CONFIGS/f"{name}.yaml"; path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and yaml.safe_load(path.read_text()) != config:
        raise FileExistsError(f"Do not overwrite a previous different configuration: {path}")
    path.write_text(yaml.safe_dump(config),encoding="utf-8")
    return path.relative_to(ROOT).as_posix()


def named(base,name,**changes):
    return dict(base,**changes,run_dir=f"experiments/{name}",checkpoint_dir=f"checkpoints/{name}")


def initial_plan():
    if PLAN.exists(): print("Follow-up plan already registered"); return
    values={}
    for method in ("supervised","confidence","naive","threshold"):
        root=ROOT/f"experiments/{method}_10_seed42_60ep"
        assert read(root/"training-summary.json")["status"] == "completed"
        values[method]=read(root/"best-validation.json")["miou"]
    winner=max(("confidence","naive","threshold"),key=lambda m:values[m])
    supervised=yaml.safe_load((ROOT/"configs/continuation_20261104/supervised_60ep.yaml").read_text())
    selected=yaml.safe_load((ROOT/f"configs/continuation_20261104/{winner}_60ep.yaml").read_text())
    confidence=yaml.safe_load((ROOT/"configs/continuation_20261104/confidence_60ep.yaml").read_text())
    jobs=[]
    for budget in (5,20):
        for method,base in (("supervised",supervised),(winner,selected)):
            name=f"{method}_{budget}_seed42_60ep"
            config=named(base,name,budget=budget,study="annotation_efficiency",variant="default")
            jobs.append({"config":save_config(name,config),"question":"H5: within-budget supervision versus strongest core SSL; fixed 60 epochs, different steps across budgets"})
    for variant,changes,hypothesis in (("tau06",{"confidence_threshold":0.6},"H3: early pseudo-label availability"),
                                       ("band2",{"boundary_weight":2.0},"H4: uncertainty-band CE reweighting")):
        name=f"confidence_{variant}_10_seed42_60ep"
        config=named(confidence,name,study="one_factor_ablation",variant=variant,**changes)
        jobs.append({"config":save_config(name,config),"question":hypothesis})
    write_json(PLAN,{"status":"registered", "registered_utc":datetime.now(timezone.utc).isoformat(), "selection_data":"validation only; no official test accessed",
               "core_validation_miou":values,"annotation_efficiency_ssl":winner,
               "annotation_selection_rule":"Highest best validation mIoU among three completed core SSL methods; same fixed seed42 settings across budgets",
               "planned_jobs":jobs,"principal_seed_selection":"Pick the strongest confidence-weighted variant retaining the shared supervised objective (default or tau06) by validation mIoU, then repeat it plus supervision with seeds43,44. Band2 is a separate labeled-objective ablation.",
               "principal_selection_candidates":["default","tau06"],
               "scope_limit":"Four budget runs, two one-factor ablations, four additional training-seed runs. No random sweep or combined-factor variant.",
               "compute_estimate":"Measured reference: supervised 10% 20.7 min; confidence 10% 32.5 min per 60 epochs. 5%/20% cost varies with 19/74 labeled batches per epoch; inspect actual durations."})
    refresh(); print(f"Selected {winner} for annotation-efficiency study; registered six bounded jobs")


def repeated_plan():
    plan=read(PLAN)
    if "repeated_seed_jobs" in plan: print("Repeated-seed plan already registered"); return
    for job in plan["planned_jobs"]:
        config=yaml.safe_load((ROOT/job["config"]).read_text())
        assert read(ROOT/config["run_dir"]/"training-summary.json")["status"] == "completed"
    candidates={"default":ROOT/"configs/continuation_20261104/confidence_60ep.yaml",
                "tau06":CONFIGS/"confidence_tau06_10_seed42_60ep.yaml"}
    scores={v:read(ROOT/yaml.safe_load(p.read_text())["run_dir"]/"best-validation.json")["miou"] for v,p in candidates.items()}
    variant=max(scores,key=scores.get); selected=yaml.safe_load(candidates[variant].read_text())
    supervised=yaml.safe_load((ROOT/"configs/continuation_20261104/supervised_60ep.yaml").read_text())
    jobs=[]
    for seed in (43,44):
        for method,base,key in (("supervised",supervised,"default"),("confidence",selected,variant)):
            suffix="" if key == "default" else f"_{key}"
            name=f"{method}{suffix}_10_seed{seed}_60ep"
            config=named(base,name,seed=seed,study="principal_repeats",variant=key)
            jobs.append({"config":save_config(name,config),"question":"H6: independent training randomness for the final principal comparison"})
    plan.update({"confidence_variant_validation_miou":scores,"principal_confidence_variant":variant,
                 "principal_variant_fixed_utc":datetime.now(timezone.utc).isoformat(),
                 "principal_selection_candidates":list(candidates),
                 "band2_role":"Independent within-confidence labeled-objective ablation; excluded from primary variant selection to preserve the matched supervised objective",
                 "principal_seed42_config":str(candidates[variant].relative_to(ROOT)),"repeated_seed_jobs":jobs,
                 "selection_limit":"Variant selected on seed42 validation; later seed results and final test cannot change it."})
    write_json(PLAN,plan); refresh(); print(f"Registered seeds43,44 for supervision and confidence variant {variant}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--repeated-seeds",action="store_true"); args=parser.parse_args()
    repeated_plan() if args.repeated_seeds else initial_plan()
