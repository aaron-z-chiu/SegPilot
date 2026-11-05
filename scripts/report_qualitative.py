"""Replot cached, verified fixed validation predictions at their final print size."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from scripts.audit_continuation_data import COLORS, CLASS_NAMES


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--diagnostics",required=True); parser.add_argument("--prefix",default="qualitative")
    parser.add_argument("--main-methods",nargs=2,help="Two cached model keys for the three-example figure")
    args=parser.parse_args()
    folder=Path(args.diagnostics); metadata=json.loads((folder/"completed.json").read_text())
    names=list(metadata["checkpoints"])
    labels={name:name.replace("_"," ").title() for name in names}
    if metadata.get("phase") == "final":
        plan=json.loads(Path("experiments/research_completion_20261104/followup-plan.json").read_text())
        labels["confidence"]=rf"Confidence ($\tau={0.6 if plan['principal_confidence_variant'] == 'tau06' else 0.8}$)"
    elif metadata.get("phase") == "ablations":
        labels.update({"default":r"Confidence ($b=1$)","tau06":r"Confidence ($\tau=0.6$)","band2":r"Confidence ($b=2$)"})
    if args.main_methods:
        assert all(name in names for name in args.main_methods)
    cache={name:np.load(folder/f"student-{index}"/"fixed-examples.npz") for index,name in enumerate(names)}
    reference=cache[names[0]]; ids=reference["ids"].tolist()
    report=Path("Report/figures"); report.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"serif","font.size":8,"pdf.fonttype":42})
    for suffix,samples,methods,height in (("main",["Abyssinian_197","Russian_Blue_139","Russian_Blue_183"],args.main_methods or names[:2],5.5),
                                          ("appendix",ids,names,8.0)):
        fig,axes=plt.subplots(len(samples),len(methods)+2,figsize=(7.1,height),constrained_layout=True)
        for row,sample in enumerate(samples):
            index=ids.index(sample)
            axes[row,0].imshow(reference["images"][index]); axes[row,1].imshow(COLORS[reference["targets"][index]],interpolation="nearest")
            axes[row,0].text(0.5,-0.04,sample,ha="center",va="top",transform=axes[row,0].transAxes,fontsize=7)
            for col,name in enumerate(methods,start=2):
                assert cache[name]["ids"].tolist() == ids
                axes[row,col].imshow(COLORS[cache[name]["predictions"][index]],interpolation="nearest")
            for axis in axes[row]: axis.axis("off")
        headers=["Input","Trimap"]+[f"{labels[name]}\nepoch {metadata['checkpoints'][name]['epoch']}" for name in methods]
        for axis,header in zip(axes[0],headers): axis.set_title(header,fontsize=8)
        fig.legend(handles=[Patch(color=c/255,label=n) for c,n in zip(COLORS,CLASS_NAMES)],loc="outside lower center",ncols=3,frameon=False,fontsize=7)
        fig.savefig(report/f"{args.prefix}_{suffix}.pdf",bbox_inches="tight")
        fig.savefig(report/f"{args.prefix}_{suffix}.png",dpi=240,bbox_inches="tight"); plt.close(fig)
    teacher=folder/"teacher-confidence"/"fixed-examples.npz"
    if teacher.exists():
        data=np.load(teacher); samples=["Abyssinian_197","Russian_Blue_139","Russian_Blue_183"]
        fig,axes=plt.subplots(3,5,figsize=(7.1,4.5),constrained_layout=True)
        for row,sample in enumerate(samples):
            index=data["ids"].tolist().index(sample)
            axes[row,0].imshow(data["images"][index]); axes[row,1].imshow(COLORS[data["targets"][index]],interpolation="nearest")
            axes[row,2].imshow(COLORS[data["predictions"][index]],interpolation="nearest")
            heat=axes[row,3].imshow(data["confidences"][index],vmin=0,vmax=1,cmap="viridis",interpolation="nearest")
            axes[row,4].imshow(data["selected"][index],vmin=0,vmax=1,cmap="gray",interpolation="nearest")
            axes[row,0].text(0.5,-0.04,sample,ha="center",va="top",transform=axes[row,0].transAxes,fontsize=7)
            for axis in axes[row]: axis.axis("off")
        for axis,title in zip(axes[0],["Input","Trimap","Teacher target","Confidence","Selected pixels"]): axis.set_title(title,fontsize=8)
        fig.colorbar(heat,ax=axes[:,3],location="bottom",shrink=0.85,pad=0.02,label="Teacher confidence")
        fig.savefig(report/f"{args.prefix}_teacher_confidence.pdf",bbox_inches="tight")
        fig.savefig(report/f"{args.prefix}_teacher_confidence.png",dpi=240,bbox_inches="tight"); plt.close(fig)
    print("Print-sized report-local qualitative PDFs generated from cached validation predictions")


if __name__ == "__main__": main()
