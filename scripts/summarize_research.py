"""Aggregate completed research runs; export raw results and report-local vector assets."""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from scripts.execution_state import ROOT
from src.utils.runtime import file_hash, write_json

LABELS={"supervised":"Supervised","confidence":"Confidence weighted","naive":"Naive pseudo-labels","threshold":"Fixed threshold"}
COLORS={"supervised":"#145da0","confidence":"#bd5a16","naive":"#33814c","threshold":"#8857a4"}
METHOD_ORDER=("supervised","naive","threshold","confidence")
VARIANT_ORDER={"default":0,"tau06":1,"band2":2}
VARIANT_COLORS={"default":COLORS["confidence"],"tau06":"#168986","band2":"#9f4269"}
REPORT=ROOT/"Report"


def read(path): return json.loads(Path(path).read_text())


def collect():
    # Restrict aggregation to the registered study, so future reproductions cannot enter its tables.
    registered={f"experiments/{m}_10_seed42_60ep" for m in LABELS}
    plan_file=ROOT/"experiments/research_completion_20261104/followup-plan.json"
    if plan_file.exists():
        plan=read(plan_file)
        for job in plan.get("planned_jobs",[])+plan.get("repeated_seed_jobs",[])+plan.get("additional_control_jobs",[]):
            registered.add(yaml.safe_load((ROOT/job["config"]).read_text())["run_dir"])
    records=[]
    for summary_file in ROOT.glob("experiments/**/training-summary.json"):
        if summary_file.parent.relative_to(ROOT).as_posix() not in registered: continue
        summary=read(summary_file)
        if summary.get("status") != "completed" or summary.get("development_smoke"): continue
        run=summary_file.parent; config=yaml.safe_load((run/"config.yaml").read_text())
        if config["epochs"] != 60: continue
        history=read(run/"history.json"); best=read(run/"best-validation.json"); meta=read(run/"metadata.json")
        assert len(history) == summary["epochs_completed"] == 60
        checkpoint=ROOT/config["checkpoint_dir"]/"best.pt"
        records.append({"run":run.relative_to(ROOT).as_posix(),"method":config["method"],"variant":config.get("variant","default"),
             "study":config.get("study","core"),"seed":config["seed"],"budget":config["budget"],"epochs":60,
             "best_epoch":best["epoch"],"miou":best["miou"],"dice":best["dice"],"boundary_f1":best["boundary_f1"],
             "foreground_iou":best["per_class_iou"][0],"background_iou":best["per_class_iou"][1],"uncertain_iou":best["per_class_iou"][2],
             "validation_loss":best["loss"],"wall_seconds":summary["training_wall_seconds"],"training_seconds":summary["training_only_seconds"],
             "median_training_epoch_seconds":float(np.median([r["training_seconds"] for r in history[1:]])),
             "peak_gib":summary["peak_allocated_bytes_all_epochs"]/2**30,"optimizer_steps":summary["optimizer_steps"],
             "threshold":config.get("confidence_threshold"),"boundary_ce_weight":config["boundary_weight"],
             "checkpoint_sha256":file_hash(checkpoint),"split_sha256":meta["split_sha256"],"history":history,"config":config})
    return sorted(records,key=lambda r:(r["budget"],r["method"],r["variant"],r["seed"]))


def savefig(fig,name):
    folder=REPORT/"figures"; folder.mkdir(parents=True,exist_ok=True)
    fig.savefig(folder/f"{name}.pdf",bbox_inches="tight")
    fig.savefig(folder/f"{name}.png",dpi=230,bbox_inches="tight"); plt.close(fig)


def table(name,columns,header,rows):
    target=REPORT/"tables"/f"{name}.tex"; target.parent.mkdir(parents=True,exist_ok=True)
    text=f"\\begin{{tabular}}{{{columns}}}\\toprule\n"+" & ".join(header)+r" \\ \midrule"+"\n"
    text+="".join(" & ".join(map(str,row))+r" \\"+"\n" for row in rows)
    target.write_text(text+"\\bottomrule\\end{tabular}\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--output",required=True); parser.add_argument("--final",action="store_true"); args=parser.parse_args()
    output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
    if (output/"summary.json").exists(): raise FileExistsError("Preserve prior analysis; use a new output directory")
    records=collect(); plan_file=ROOT/"experiments/research_completion_20261104/followup-plan.json"
    plan=read(plan_file) if plan_file.exists() else {}
    if args.final:
        assert "principal_confidence_variant" in plan
        for method,variant in (("supervised","default"),("confidence",plan["principal_confidence_variant"])):
            assert {r["seed"] for r in records if (r["method"],r["variant"],r["budget"]) == (method,variant,10)} == {42,43,44}
    flat=[{k:v for k,v in r.items() if k not in ("history","config")} for r in records]
    with (output/"all-runs.csv").open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    groups={}
    for r in records: groups.setdefault((r["method"],r["variant"],r["budget"]),[]).append(r)
    aggregate=[]
    for (method,variant,budget),runs in sorted(groups.items()):
        row={"method":method,"variant":variant,"budget":budget,"n":len(runs),"seeds":[r["seed"] for r in runs]}
        for key in ("miou","dice","boundary_f1","foreground_iou","background_iou","uncertain_iou"):
            row[key+"_mean"]=float(np.mean([r[key] for r in runs]))
            row[key+"_sample_sd"]=float(np.std([r[key] for r in runs],ddof=1)) if len(runs)>1 else None
        aggregate.append(row)
    plt.rcParams.update({"font.family":"serif","font.size":8,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    core={r["method"]:r for r in records if r["budget"] == 10 and r["seed"] == 42 and r["variant"] == "default"}
    core={method:core[method] for method in METHOD_ORDER if method in core}
    if len(core) == 4:
        fig,axes=plt.subplots(1,3,figsize=(7.1,2.45),constrained_layout=True)
        for method,r in core.items():
            for axis,key,label in zip(axes,("miou","dice","boundary_f1"),("mIoU","Macro Dice","Boundary F1")):
                axis.plot([h["epoch"] for h in r["history"]],[h["validation"][key] for h in r["history"]],color=COLORS[method],label=LABELS[method])
                axis.set(xlabel="Epoch",ylabel=label); axis.grid(alpha=0.15)
        fig.legend(*axes[0].get_legend_handles_labels(),loc="outside upper center",ncols=4,frameon=False,fontsize=7); savefig(fig,"core_validation_curves")
        fig,axes=plt.subplots(1,3,figsize=(7.1,2.4),constrained_layout=True)
        for method,r in core.items():
            if method == "supervised": continue
            for axis,key,label in zip(axes,("coverage","mean_confidence","effective_weight"),("Selected coverage","Teacher confidence","Effective weight")):
                axis.plot([h["epoch"] for h in r["history"]],[h["pseudo_labels"][key] if h["pseudo_labels"][key] is not None else np.nan for h in r["history"]],color=COLORS[method],label=LABELS[method])
                axis.set(xlabel="Epoch",ylabel=label,ylim=(0,1)); axis.grid(alpha=0.15)
        fig.legend(*axes[0].get_legend_handles_labels(),loc="outside upper center",ncols=3,frameon=False,fontsize=7); savefig(fig,"pseudo_coverage_confidence")
        table("core_per_class","lrrr",["Method","Foreground","Background","Uncertain"],
              [[LABELS[m],f"{r['foreground_iou']:.4f}",f"{r['background_iou']:.4f}",f"{r['uncertain_iou']:.4f}"] for m,r in core.items()])
        table("compute_cost","lrrrr",["Method","Updates","Train min","Median s/ep","Peak GiB"],
              [[LABELS[m],r["optimizer_steps"],f"{r['training_seconds']/60:.2f}",f"{r['median_training_epoch_seconds']:.2f}",f"{r['peak_gib']:.3f}"] for m,r in core.items()])
    winner=plan.get("annotation_efficiency_ssl")
    budget_rows=[r for r in records if r["method"] in ("supervised",winner) and r["variant"] == "default" and r["seed"] == 42]
    if winner and {r["budget"] for r in budget_rows} == {5,10,20}:
        fig,axes=plt.subplots(1,2,figsize=(7.1,2.6),constrained_layout=True)
        for method in ("supervised",winner):
            runs=sorted([r for r in budget_rows if r["method"] == method],key=lambda r:r["budget"])
            for axis,key,title in zip(axes,("miou","boundary_f1"),("Validation mIoU","Validation Boundary F1")):
                axis.plot([r["budget"] for r in runs],[r[key] for r in runs],"o-",color=COLORS[method],label=LABELS[method])
                axis.set(xlabel="Labeled training images (%)",ylabel=title,xticks=[5,10,20]); axis.grid(alpha=0.15)
        axes[0].legend(frameon=False,fontsize=7); savefig(fig,"label_efficiency")
        table("label_efficiency","rlrrr",["Labels","Method","mIoU","Dice","BF1"],
              [[f"{r['budget']}\\%",LABELS[r["method"]],f"{r['miou']:.4f}",f"{r['dice']:.4f}",f"{r['boundary_f1']:.4f}"] for r in sorted(budget_rows,key=lambda r:(r["budget"],r["method"]))])
    ablations=sorted([r for r in records if r["method"] == "confidence" and r["budget"] == 10 and r["seed"] == 42],key=lambda r:VARIANT_ORDER[r["variant"]])
    if len(ablations)>=3:
        table("confidence_ablations","lrrrrr",["Variant",r"$\tau$","Band CE","mIoU","Uncertain IoU","BF1"],
              [[{"default":"Default","tau06":"Lower threshold","band2":"Uncertain CE"}[r["variant"]],r["threshold"],r["boundary_ce_weight"],f"{r['miou']:.4f}",f"{r['uncertain_iou']:.4f}",f"{r['boundary_f1']:.4f}"] for r in ablations])
        fig,axes=plt.subplots(1,2,figsize=(7.1,2.6),constrained_layout=True)
        for r in ablations:
            label={"default":"Default","tau06":"Threshold 0.6","band2":"Uncertain-band CE x2"}[r["variant"]]
            axes[0].plot([h["epoch"] for h in r["history"]],[h["validation"]["miou"] for h in r["history"]],label=label,color=VARIANT_COLORS[r["variant"]])
            axes[1].plot([h["epoch"] for h in r["history"]],[h["pseudo_labels"]["coverage"] if h["pseudo_labels"]["coverage"] is not None else np.nan for h in r["history"]],label=label,color=VARIANT_COLORS[r["variant"]])
        axes[0].set(xlabel="Epoch",ylabel="Validation mIoU"); axes[1].set(xlabel="Epoch",ylabel="Selected coverage",ylim=(0,1))
        for axis in axes: axis.grid(alpha=0.15); axis.legend(frameon=False,fontsize=6)
        savefig(fig,"confidence_ablations")
    objective=[r for r in records if r["seed"] == 42 and r["budget"] == 10 and r["method"] in ("supervised","confidence") and r["variant"] in ("default","band2")]
    objective.sort(key=lambda r:(r["boundary_ce_weight"],METHOD_ORDER.index(r["method"])))
    if len(objective) == 4:
        table("objective_control_validation","lrrrr",["Method","Band CE","mIoU","Uncertain IoU","BF1"],
              [[LABELS[r["method"]],r["boundary_ce_weight"],f"{r['miou']:.4f}",f"{r['uncertain_iou']:.4f}",f"{r['boundary_f1']:.4f}"] for r in objective])
    selected=plan.get("principal_confidence_variant")
    principal=[r for r in aggregate if r["budget"] == 10 and (r["method"],r["variant"]) in (("supervised","default"),("confidence",selected))]
    principal.sort(key=lambda r:METHOD_ORDER.index(r["method"]))
    if selected and len(principal) == 2 and all(r["n"] == 3 for r in principal):
        fmt=lambda r,key:f"${r[key+'_mean']:.4f}\\pm{r[key+'_sample_sd']:.4f}$"
        table("principal_validation","lrrrr",["Method","n","mIoU","Dice","BF1"],
              [["Supervised" if r["method"] == "supervised" else rf"Confidence ($\tau={0.6 if selected == 'tau06' else 0.8}$)",3,fmt(r,"miou"),fmt(r,"dice"),fmt(r,"boundary_f1")] for r in principal])
        table("principal_validation_classes","lrrr",["Method","Foreground IoU","Background IoU","Uncertain IoU"],
              [[LABELS[r["method"]],fmt(r,"foreground_iou"),fmt(r,"background_iou"),fmt(r,"uncertain_iou")] for r in principal])
        paired=[]
        for seed in (42,43,44):
            a=next(r for r in records if (r["method"],r["variant"],r["budget"],r["seed"]) == ("supervised","default",10,seed))
            b=next(r for r in records if (r["method"],r["variant"],r["budget"],r["seed"]) == ("confidence",selected,10,seed))
            paired.append({"seed":seed,"supervised_miou":a["miou"],"confidence_miou":b["miou"],"difference":b["miou"]-a["miou"]})
        table("principal_per_seed","rrrr",["Seed","Supervised mIoU","Confidence mIoU","Difference"],
              [[p["seed"],f"{p['supervised_miou']:.4f}",f"{p['confidence_miou']:.4f}",f"${p['difference']:+.4f}$"] for p in paired])
    else: paired=[]
    write_json(output/"summary.json",{"status":"completed_observations_only","runs":flat,"groups":aggregate,
               "principal_variant":selected,"principal_paired_validation":paired,
               "principal_paired_validation_mean":float(np.mean([p["difference"] for p in paired])) if paired else None,
               "principal_paired_validation_sample_sd":float(np.std([p["difference"] for p in paired],ddof=1)) if len(paired)>1 else None,
               "official_test_used_for_selection":False,
               "source_script_sha256":file_hash(__file__)})
    print(f"Aggregated {len(records)} completed 60-epoch runs; no pending measurements fabricated")


if __name__ == "__main__": main()
