"""Generate report-local vector figures and tables from verified experiment records."""
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/"Report"


def export(fig,name):
    directory=REPORT/"figures"; directory.mkdir(exist_ok=True,parents=True)
    fig.savefig(directory/f"{name}.pdf",bbox_inches="tight")
    fig.savefig(directory/f"{name}.png",dpi=210,bbox_inches="tight")
    plt.close(fig)


def methodology():
    fig,axis=plt.subplots(figsize=(7.1,3.35)); axis.set(xlim=(0,11.4),ylim=(0,5.4)); axis.axis("off")
    def box(x,y,w,h,text,color="#e9f0f7"):
        axis.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.07,rounding_size=0.09",facecolor=color,edgecolor="#24486a",linewidth=0.9))
        axis.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=8)
    def arrow(a,b,label=None,dashed=False):
        axis.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=10,color="#24486a",linewidth=1,linestyle="--" if dashed else "-"))
        if label:
            axis.text((a[0]+b[0])/2+(0.38 if a[0] == b[0] else 0),
                      (a[1]+b[1])/2+(0 if a[0] == b[0] else 0.14),label,ha="center",fontsize=7)
    box(0.15,4.05,1.6,0.65,"Labeled images\nand trimaps")
    box(3.5,4.05,1.8,0.65,r"Student $f_\theta$")
    box(8.0,4.05,2.5,0.65,"Supervised objective $L_s$")
    arrow((1.85,4.38),(3.38,4.38)); arrow((5.4,4.38),(7.88,4.38))
    box(0.15,1.68,1.6,0.7,"Unlabeled\nimages")
    box(2.3,2.65,1.2,0.6,"Weak view")
    box(4.05,2.65,1.65,0.6,"EMA teacher\n"+r"$f_{\bar\theta}$")
    box(6.2,2.65,1.7,0.6,"Pseudo-labels\n"+r"$\hat y$, confidence $c$")
    box(8.5,2.65,2.2,0.6,"Select and weight\n"+r"$w=\mathbf{1}[c\geq\tau]c^\gamma$", "#fff0df")
    arrow((1.85,2.2),(2.24,2.95)); arrow((3.6,2.95),(3.94,2.95)); arrow((5.8,2.95),(6.08,2.95)); arrow((8.0,2.95),(8.38,2.95))
    box(2.3,1.0,1.2,0.6,"Strong view")
    box(4.05,1.0,1.65,0.6,r"Student $f_\theta$")
    box(8.5,1.0,2.2,0.6,"Weighted objective\n$L_u$")
    arrow((1.85,1.85),(2.24,1.3)); arrow((3.6,1.3),(3.94,1.3)); arrow((5.8,1.3),(8.38,1.3))
    arrow((9.6,2.55),(9.6,1.72)); arrow((4.85,1.75),(4.85,2.5),"EMA",True)
    axis.text(4.4,3.67,"shared student weights",ha="center",fontsize=7,color="#4c6278")
    axis.text(5.7,0.12,r"Optimize student: $L_s+\lambda(t)L_u$   |   Teacher update: $\bar\theta\leftarrow\alpha\bar\theta+(1-\alpha)\theta$",ha="center",fontsize=8)
    fig.tight_layout(pad=0.4); export(fig,"framework")


def convergence():
    path=ROOT/"experiments/supervised_10_seed42_60ep/history.json"
    if not path.exists(): return
    h=json.loads(path.read_text()); original=json.loads((ROOT/"experiments/supervised_10_seed42/history.json").read_text())
    fig,axes=plt.subplots(1,2,figsize=(7.1,2.55),constrained_layout=True)
    x=[r["epoch"] for r in h]
    axes[0].plot(x,[r["train_loss"] for r in h],label="Training",color="#145da0")
    axes[0].plot(x,[r["validation"]["loss"] for r in h],label="Validation",color="#bd5a16")
    axes[0].set(xlabel="Epoch",ylabel="CE + 0.5 soft Dice",title="Supervised convergence")
    axes[1].plot(x,[r["validation"]["miou"] for r in h],label="60-epoch mIoU",color="#145da0")
    axes[1].plot([r["epoch"] for r in original],[r["validation"]["miou"] for r in original],"--",label="20-epoch mIoU",color="#777777")
    axes[1].plot(x,[r["validation"]["boundary_f1"] for r in h],label="60-epoch Boundary F1",color="#33814c")
    axes[1].set(xlabel="Epoch",ylabel="Validation score",title="Schedule/budget validation")
    for a in axes: a.grid(alpha=0.15); a.legend(frameon=False,fontsize=7)
    export(fig,"supervised_convergence")


def main():
    plt.rcParams.update({"font.family":"serif","font.size":8,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42,"ps.fonttype":42})
    methodology(); convergence()
    tables=REPORT/"tables"; tables.mkdir(exist_ok=True)
    rows=[]
    for method in ("supervised","naive","threshold","confidence"):
        root=ROOT/f"experiments/{method}_10_seed42_60ep"
        summary=root/"training-summary.json"
        if not summary.exists() or json.loads(summary.read_text())["status"] != "completed": continue
        best=json.loads((root/"best-validation.json").read_text())
        rows.append((method,best))
    table="\\begin{tabular}{lrrrr}\\toprule\nMethod & Epoch & mIoU & Dice & BF1 \\\\ \\midrule\n"
    for method,r in rows:
        table+=f"{method.capitalize()} & {r['epoch']} & {r['miou']:.4f} & {r['dice']:.4f} & {r['boundary_f1']:.4f} \\\\\n"
    table+="\\bottomrule\\end{tabular}\n"
    (tables/"core_validation.tex").write_text(table,encoding="utf-8")
    print(f"Report-local PDF figures and table generated from {len(rows)} completed runs")


if __name__ == "__main__": main()
