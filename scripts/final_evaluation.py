"""Freeze validation-only choices, then evaluate the locked checkpoints once on official test."""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import yaml

from scripts.execution_state import ROOT, STATE, atomic, refresh
from src.utils.runtime import file_hash, write_json

FINAL=ROOT/"results/final"
MANIFEST=FINAL/"frozen_evaluation_manifest.json"
PLAN=ROOT/"experiments/research_completion_20261104/followup-plan.json"


def read(path): return json.loads(Path(path).read_text())


def freeze():
    plan=read(PLAN)
    expected_runs=plan.get("expected_full_runs",14)
    audit=ROOT/"experiments/research_completion_20261104/final-protocol-verification.json"
    assert read(audit)["status"] == "passed", "Audit all completed runs before freezing final test selections"
    assert read(audit)["scope"] == "full" and read(audit)["runs_verified"] == expected_runs
    reload_audit=ROOT/"results/research_completion_20261104/reloaded-validation/verification.json"
    assert read(reload_audit)["status"] == "passed" and read(reload_audit)["runs_verified"] == expected_runs
    assert "repeated_seed_jobs" in plan,"Complete validation-driven selection and repeated training first"
    config_paths=[ROOT/f"configs/continuation_20261104/{m}_60ep.yaml" for m in ("supervised","naive","threshold","confidence")]
    config_paths += [ROOT/p["config"] for p in plan["planned_jobs"]+plan.get("additional_control_jobs",[])]
    config_paths += [ROOT/plan["principal_seed42_config"]]+[ROOT/p["config"] for p in plan["repeated_seed_jobs"]]
    entries={}
    for config_path in config_paths:
        config=yaml.safe_load(config_path.read_text()); run=ROOT/config["run_dir"]
        summary=read(run/"training-summary.json")
        assert summary["status"] == "completed" and summary["epochs_completed"] == 60 and not summary.get("development_smoke",False)
        checkpoint=ROOT/config["checkpoint_dir"]/"best.pt"
        state=torch.load(checkpoint,weights_only=True,map_location="cpu")
        assert state["config"] == config and state["split_sha256"] == file_hash(config["split_file"])
        best=read(run/"best-validation.json"); assert state["epoch"]+1 == best["epoch"]
        identity=run.name
        entries[identity]={"id":identity,"config_path":str(config_path.relative_to(ROOT)),"method":config["method"],
            "variant":config.get("variant","default"),"seed":config["seed"],"budget":config["budget"],
            "checkpoint":str(checkpoint.relative_to(ROOT)),"checkpoint_sha256":file_hash(checkpoint),
            "split_sha256":state["split_sha256"],"selected_epoch":best["epoch"],"selection_validation_miou":best["miou"],
            "test_result":f"results/final/{identity}/test.json"}
    selected=plan["principal_confidence_variant"]
    assert len(entries) == expected_runs, "Freeze every registered trained checkpoint, including secondary controls"
    for method,variant in (("supervised","default"),("confidence",selected)):
        assert {r["seed"] for r in entries.values() if (r["method"],r["variant"],r["budget"]) == (method,variant,10)} == {42,43,44}
    if MANIFEST.exists():
        assert read(MANIFEST)["checkpoints"] == entries,"Final selection is frozen; do not change it after test access"
        print("Existing frozen selection verified"); return
    write_json(MANIFEST,{"frozen_utc":datetime.now(timezone.utc).isoformat(),"selection_data":"validation only",
        "official_test_access_before_freeze":"Historical original 20-epoch result only; not used for selecting later methods",
        "student_only":True,"criterion":"maximum validation mIoU within each completed run",
        "principal_confidence_variant":selected,"annotation_efficiency_ssl":plan["annotation_efficiency_ssl"],
        "training_seeds":[42,43,44],"no_further_model_selection_after_test":True,"checkpoints":entries})
    state=refresh(); state["final_evaluation_status"]="selection frozen before new official-test evaluation"; atomic(STATE,state)
    print(f"Frozen {len(entries)} distinct trained checkpoints before test evaluation")


def evaluate():
    manifest=read(MANIFEST)
    for entry in manifest["checkpoints"].values():
        checkpoint=ROOT/entry["checkpoint"]
        assert file_hash(checkpoint) == entry["checkpoint_sha256"],"Frozen checkpoint changed"
        target=ROOT/entry["test_result"]
        if target.exists():
            assert read(target)["checkpoint_sha256"] == entry["checkpoint_sha256"]
            continue
        subprocess.run([str(ROOT/".venv/Scripts/python.exe"),"-m","src.evaluation.evaluate","--checkpoint",str(checkpoint),
                        "--split","test","--output",str(target)],cwd=ROOT,check=True)
        result=read(target)
        assert result["images"] == 3669 and result["pixels"] == 3669*256**2
        assert result["checkpoint_sha256"] == entry["checkpoint_sha256"] and result["seed"] == entry["seed"]
    write_json(FINAL/"evaluation-completed.json",{"status":"completed","manifest_sha256":file_hash(MANIFEST),
               "distinct_checkpoints":len(manifest["checkpoints"]),"completed_utc":datetime.now(timezone.utc).isoformat()})
    print("Frozen official-test evaluation completed")


def summarize():
    manifest=read(MANIFEST); rows=[]
    for entry in manifest["checkpoints"].values():
        result=read(ROOT/entry["test_result"])
        assert result["checkpoint_sha256"] == entry["checkpoint_sha256"]
        rows.append({**entry,"miou":result["miou"],"dice":result["dice"],"boundary_f1":result["boundary_f1"],
                     "per_class_iou":result["per_class_iou"],"foreground_iou":result["per_class_iou"][0],
                     "background_iou":result["per_class_iou"][1],"uncertain_iou":result["per_class_iou"][2]})
    groups={}
    for row in rows: groups.setdefault((row["method"],row["variant"],row["budget"]),[]).append(row)
    aggregate=[]
    for (method,variant,budget),values in sorted(groups.items()):
        entry={"method":method,"variant":variant,"budget":budget,"n":len(values),"seeds":[v["seed"] for v in values]}
        for key in ("miou","dice","boundary_f1","foreground_iou","background_iou","uncertain_iou"):
            entry[key+"_mean"]=float(np.mean([v[key] for v in values]))
            entry[key+"_sample_sd"]=float(np.std([v[key] for v in values],ddof=1)) if len(values)>1 else None
        aggregate.append(entry)
    selected=manifest["principal_confidence_variant"]
    principal=[r for r in aggregate if r["budget"] == 10 and (r["method"],r["variant"]) in (("supervised","default"),("confidence",selected))]
    assert len(principal) == 2 and all(r["n"] == 3 for r in principal)
    from scripts.summarize_research import table, LABELS, COLORS, METHOD_ORDER, VARIANT_ORDER, savefig
    principal.sort(key=lambda r:METHOD_ORDER.index(r["method"]))
    import matplotlib.pyplot as plt
    fmt=lambda r,key:f"${r[key+'_mean']:.4f}\\pm{r[key+'_sample_sd']:.4f}$"
    table("principal_test","lrrrr",["Method","n","mIoU","Dice","BF1"],
          [["Supervised" if r["method"] == "supervised" else rf"Confidence ($\tau={0.6 if selected == 'tau06' else 0.8}$)",3,fmt(r,"miou"),fmt(r,"dice"),fmt(r,"boundary_f1")] for r in principal])
    table("principal_test_classes","lrrr",["Method","Foreground IoU","Background IoU","Uncertain IoU"],
          [[LABELS[r["method"]],fmt(r,"foreground_iou"),fmt(r,"background_iou"),fmt(r,"uncertain_iou")] for r in principal])
    paired=[]
    for seed in (42,43,44):
        a=next(r for r in rows if (r["method"],r["variant"],r["budget"],r["seed"]) == ("supervised","default",10,seed))
        b=next(r for r in rows if (r["method"],r["variant"],r["budget"],r["seed"]) == ("confidence",selected,10,seed))
        paired.append({"seed":seed,"supervised_miou":a["miou"],"confidence_miou":b["miou"],"difference":b["miou"]-a["miou"]})
    table("principal_test_seeds","rrrr",["Seed","Supervised mIoU","Confidence mIoU","Difference"],
          [[r["seed"],f"{r['supervised_miou']:.4f}",f"{r['confidence_miou']:.4f}",f"${r['difference']:+.4f}$"] for r in paired])
    winner=manifest["annotation_efficiency_ssl"]
    label_rows=sorted([r for r in rows if r["seed"] == 42 and r["variant"] == "default" and r["method"] in ("supervised",winner)],key=lambda r:(r["budget"],r["method"]))
    table("label_efficiency_test","rlrrr",["Labels","Method","mIoU","Dice","BF1"],
          [[f"{r['budget']}\\%",LABELS[r["method"]],f"{r['miou']:.4f}",f"{r['dice']:.4f}",f"{r['boundary_f1']:.4f}"] for r in label_rows])
    core=[r for r in rows if r["seed"] == 42 and r["budget"] == 10 and r["variant"] == "default"]
    table("core_test","lrrrr",["Method","Epoch","mIoU","Dice","BF1"],
          [[LABELS[r["method"]],r["selected_epoch"],f"{r['miou']:.4f}",f"{r['dice']:.4f}",f"{r['boundary_f1']:.4f}"] for r in core])
    table("core_test_classes","lrrr",["Method","Foreground","Background","Uncertain"],
          [[LABELS[r["method"]],*[f"{v:.4f}" for v in r["per_class_iou"]]] for r in core])
    ablations=[r for r in rows if r["method"] == "confidence" and r["budget"] == 10 and r["seed"] == 42]
    ablations.sort(key=lambda r:VARIANT_ORDER[r["variant"]])
    names={"default":"Default","tau06":"Lower threshold","band2":"Uncertain CE"}
    table("confidence_ablations_test","lrrrrr",["Variant",r"$\tau$","Band CE","mIoU","Uncertain IoU","BF1"],
          [[names[r["variant"]],yaml.safe_load((ROOT/r["config_path"]).read_text())["confidence_threshold"],
            yaml.safe_load((ROOT/r["config_path"]).read_text())["boundary_weight"],f"{r['miou']:.4f}",f"{r['per_class_iou'][2]:.4f}",f"{r['boundary_f1']:.4f}"] for r in ablations])
    objective=[r for r in rows if r["seed"] == 42 and r["budget"] == 10 and r["method"] in ("supervised","confidence") and r["variant"] in ("default","band2")]
    objective.sort(key=lambda r:(VARIANT_ORDER[r["variant"]],METHOD_ORDER.index(r["method"])))
    objective_contrasts={}
    if len(objective) == 4:
        table("objective_control_test","lrrrr",["Method","Band CE","mIoU","Uncertain IoU","BF1"],
              [[LABELS[r["method"]],yaml.safe_load((ROOT/r["config_path"]).read_text())["boundary_weight"],f"{r['miou']:.4f}",f"{r['per_class_iou'][2]:.4f}",f"{r['boundary_f1']:.4f}"] for r in objective])
        table("objective_control_both","lrrrrr",["Method",r"$b$","Val mIoU","Test mIoU","Test uncertain IoU","Test BF1"],
              [[LABELS[r["method"]],yaml.safe_load((ROOT/r["config_path"]).read_text())["boundary_weight"],f"{r['selection_validation_miou']:.4f}",f"{r['miou']:.4f}",f"{r['per_class_iou'][2]:.4f}",f"{r['boundary_f1']:.4f}"] for r in objective])
        for variant in ("default","band2"):
            a=next(r for r in objective if (r["method"],r["variant"]) == ("supervised",variant))
            b=next(r for r in objective if (r["method"],r["variant"]) == ("confidence",variant))
            objective_contrasts[variant]={"validation_supervised_miou":a["selection_validation_miou"],
                "validation_confidence_miou":b["selection_validation_miou"],
                "validation_confidence_minus_supervised":b["selection_validation_miou"]-a["selection_validation_miou"],
                "test_supervised_miou":a["miou"],"test_confidence_miou":b["miou"],
                "test_confidence_minus_supervised":b["miou"]-a["miou"]}
    plt.rcParams.update({"font.family":"serif","font.size":8,"pdf.fonttype":42})
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.6),constrained_layout=True)
    for method in ("supervised",winner):
        values=sorted([r for r in label_rows if r["method"] == method],key=lambda r:r["budget"])
        for axis,key,label in zip(axes,("miou","boundary_f1"),("Official-test mIoU","Official-test Boundary F1")):
            axis.plot([r["budget"] for r in values],[r[key] for r in values],"o-",label=LABELS[method],color=COLORS[method])
            axis.set(xlabel="Labeled training images (%)",ylabel=label,xticks=[5,10,20])
            axis.spines[["top","right"]].set_visible(False); axis.grid(alpha=0.15)
    axes[0].legend(frameon=False,fontsize=7); savefig(fig,"label_efficiency_test")
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.7),constrained_layout=True)
    for axis,key,label in zip(axes,("miou","boundary_f1"),("Official-test mIoU","Official-test Boundary F1")):
        for seed,marker,offset in zip((42,43,44),("o","s","^"),(-0.035,0,0.035)):
            values=[next(r[key] for r in rows if (r["method"],r["variant"],r["budget"],r["seed"]) == (method,variant,10,seed))
                    for method,variant in (("supervised","default"),("confidence",selected))]
            axis.plot([offset,1+offset],values,color="#999999",linewidth=0.7,zorder=1)
            axis.scatter([offset,1+offset],values,c=[COLORS["supervised"],COLORS["confidence"]],marker=marker,s=26,label=f"Seed {seed}",zorder=3)
        ordered=[next(r for r in principal if r["method"] == method) for method in ("supervised","confidence")]
        axis.errorbar([0.12,1.12],[r[key+"_mean"] for r in ordered],yerr=[r[key+"_sample_sd"] for r in ordered],fmt="D",markersize=4,color="black",capsize=3,linewidth=0.9,label=r"Mean $\pm$ sample SD",zorder=4)
        axis.set(xticks=[0,1],xticklabels=["Supervised",rf"Confidence ($\tau={0.6 if selected == 'tau06' else 0.8}$)"],ylabel=label,xlim=(-0.25,1.35))
        axis.spines[["top","right"]].set_visible(False); axis.grid(axis="y",alpha=0.15)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="outside upper center",ncols=4,frameon=False,fontsize=7); savefig(fig,"principal_test_seeds")
    write_json(FINAL/"summary.json",{"manifest_sha256":file_hash(MANIFEST),"per_run":rows,"groups":aggregate,"principal":principal,
               "principal_paired_test":paired,"principal_paired_test_mean":float(np.mean([r["difference"] for r in paired])),
               "principal_paired_test_sample_sd":float(np.std([r["difference"] for r in paired],ddof=1)),
               "single_seed_objective_control":objective_contrasts,
               "selection_unchanged_after_test":True,"standard_deviation":"sample SD across independently trained seeds, ddof=1"})
    state=refresh(); state["final_evaluation_status"]="completed; frozen selections unchanged"; atomic(STATE,state)
    print("Final tables generated from all frozen checkpoint results; no best-seed selection")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("action",choices=("freeze","evaluate","summarize")); args=parser.parse_args()
    {"freeze":freeze,"evaluate":evaluate,"summarize":summarize}[args.action]()
