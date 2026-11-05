"""Compare fixed validation examples and post-hoc teacher reliability, without training."""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch

from scripts.audit_continuation_data import SAMPLES, COLORS, CLASS_NAMES
from src.datasets.pets import LabeledPets, MEAN, STD, load_manifest
from src.evaluation.diagnostics import PredictionDiagnostics
from src.evaluation.metrics import SegmentationMetrics
from src.models.unet import UNet
from src.training.engine import make_loader
from src.utils.runtime import file_hash, seed_everything, writable_path, write_json


@torch.inference_mode()
def inspect(path, output, teacher=False):
    state = torch.load(path, weights_only=True, map_location="cpu")
    config = state["config"]
    seed_everything(config["seed"])
    assert file_hash(config["split_file"]) == state["split_sha256"]
    manifest = load_manifest(config["split_file"])
    assert not set(manifest["val"]) & set(manifest["train"])
    dataset = LabeledPets(config["data_root"], manifest["val"], config["image_size"])
    model = UNet(base_channels=config["base_channels"], depth=config["depth"]).cuda().eval()
    model.load_state_dict(state["teacher"] if teacher else state["model"])
    all_pixels = SegmentationMetrics()
    diagnostics = PredictionDiagnostics(threshold=config.get("confidence_threshold",0.8),
                                       select_all=not teacher or config["method"] == "naive")
    examples, per_image = {}, []
    for batch in make_loader(dataset, config):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(batch["image"].cuda())
        confidence, prediction = logits.float().softmax(1).max(1)
        if not teacher:
            prediction = logits.argmax(1)  # Match the primary evaluator's exact prediction operation.
        confidence, prediction, truth = confidence.cpu().numpy(), prediction.cpu().numpy(), batch["mask"].numpy()
        all_pixels.update(prediction, truth)
        diagnostics.update(confidence, prediction, truth)
        for index, (sample, pred, target) in enumerate(zip(batch["id"], prediction, truth)):
            metric = SegmentationMetrics(); metric.update(pred,target)
            result = metric.compute()
            per_image.append({"id": sample, "miou": result["miou"], "dice": result["dice"], "boundary_f1": result["boundary_f1"],
                              "foreground_iou": result["per_class_iou"][0], "background_iou": result["per_class_iou"][1],
                              "boundary_uncertain_iou": result["per_class_iou"][2]})
            if sample in SAMPLES:
                rgb = np.clip(batch["image"][index].permute(1,2,0).numpy()*np.array(STD)+np.array(MEAN),0,1)
                selection=np.ones_like(pred,dtype=bool) if not teacher or config["method"] == "naive" else confidence[index] >= config.get("confidence_threshold",0.8)
                examples[sample] = {"rgb": rgb, "target": target, "prediction": pred, "metrics": result,
                                    "confidence":confidence[index],"selected":selection}
    result = all_pixels.compute()
    if not teacher:
        expected = state["history"][-1]["validation"]
        for key in ("miou","dice","boundary_f1","confusion_matrix"):
            assert expected[key] == result[key], f"Reloaded validation changed: {key}"
    write_json(output / "validation.json", {"checkpoint": str(path), "checkpoint_sha256": file_hash(path),
               "split_sha256": state["split_sha256"], "epoch": state["epoch"]+1, "teacher": teacher,
               "split": "val", "view": "clean deterministic validation; no jitter", **result})
    write_json(output / "diagnostics.json", {"post_training_only": True, "used_for_optimization_or_threshold_selection": False,
               "threshold": config.get("confidence_threshold",0.8) if teacher else None,
               "view": "clean validation differs from weakly augmented training views; not unlabeled-target accuracy",
               **diagnostics.compute()})
    with (output / "validation-per-image.csv").open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(per_image[0])); writer.writeheader(); writer.writerows(per_image)
    np.savez_compressed(output/"fixed-examples.npz",ids=np.asarray(SAMPLES),
                        images=np.asarray([examples[s]["rgb"] for s in SAMPLES]),
                        targets=np.asarray([examples[s]["target"] for s in SAMPLES],dtype=np.uint8),
                        predictions=np.asarray([examples[s]["prediction"] for s in SAMPLES],dtype=np.uint8),
                        confidences=np.asarray([examples[s]["confidence"] for s in SAMPLES],dtype=np.float32),
                        selected=np.asarray([examples[s]["selected"] for s in SAMPLES],dtype=bool),
                        epoch=np.asarray(state["epoch"]+1))
    return examples, state["epoch"]+1, diagnostics.compute()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("supervised","confidence","all","final","ablations"), required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = writable_path(args.output)
    if (output / "completed.json").exists():
        raise FileExistsError("Diagnostic output already exists; use a new output")
    output.mkdir(parents=True,exist_ok=True)
    if args.phase == "supervised":
        paths = {"Original 20-epoch schedule": Path("checkpoints/supervised_10_seed42/best.pt"),
                 "60-epoch schedule at epoch 20": Path("checkpoints/supervised_10_seed42_60ep/epoch_020.pt"),
                 "Supervised 60-epoch best": Path("checkpoints/supervised_10_seed42_60ep/best.pt")}
    elif args.phase == "ablations":
        paths={"default":Path("checkpoints/confidence_10_seed42_60ep/best.pt"),
               "tau06":Path("checkpoints/confidence_tau06_10_seed42_60ep/best.pt"),
               "band2":Path("checkpoints/confidence_band2_10_seed42_60ep/best.pt")}
    elif args.phase == "final":
        plan=json.loads(Path("experiments/research_completion_20261104/followup-plan.json").read_text())
        import yaml
        chosen=yaml.safe_load(Path(plan["principal_seed42_config"]).read_text())
        paths={"supervised":Path("checkpoints/supervised_10_seed42_60ep/best.pt"),
               "confidence":Path(chosen["checkpoint_dir"])/"best.pt"}
        winner=plan["annotation_efficiency_ssl"]
        extra=Path(f"checkpoints/{winner}_10_seed42_60ep/best.pt")
        if extra not in paths.values(): paths[f"core_{winner}"]=extra
    else:
        methods = ["supervised","confidence"] if args.phase == "confidence" else ["supervised","confidence","naive","threshold"]
        paths = {method:Path(f"checkpoints/{method}_10_seed42_60ep/best.pt") for method in methods}
    examples, epochs, quality = {}, {}, {}
    for index, (name,path) in enumerate(paths.items()):
        folder = output / f"student-{index}"
        folder.mkdir(exist_ok=True)
        examples[name], epochs[name], quality[name] = inspect(path,folder)
    for overlay in (False,True):
        fig, axes = plt.subplots(len(SAMPLES), len(paths)+2, figsize=(3*(len(paths)+2), 15.5), constrained_layout=True)
        reference = next(iter(examples.values()))
        for row,sample in enumerate(SAMPLES):
            axes[row,0].imshow(reference[sample]["rgb"])
            axes[row,0].set_title(sample,fontsize=9)
            axes[row,1].imshow(COLORS[reference[sample]["target"]],interpolation="nearest")
            axes[row,1].set_title("Ground truth",fontsize=9)
            for column,(name,data) in enumerate(examples.items(),start=2):
                values = data[sample]
                view = 0.6*values["rgb"]+0.4*COLORS[values["prediction"]]/255 if overlay else COLORS[values["prediction"]]
                axes[row,column].imshow(view,interpolation="nearest")
                axes[row,column].set_title(f"{name}\nepoch {epochs[name]} | mIoU {values['metrics']['miou']:.3f}",fontsize=8)
            for axis in axes[row]: axis.axis("off")
        fig.legend(handles=[Patch(color=c/255,label=n) for c,n in zip(COLORS,CLASS_NAMES)],loc="outside lower center",ncols=3,frameon=False)
        fig.suptitle("Fixed validation examples | " + ("prediction overlays" if overlay else "three-class predictions"),fontsize=13)
        suffix = "overlays" if overlay else "masks"
        fig.savefig(output/f"qualitative-{suffix}.png",dpi=190)
        fig.savefig(output/f"qualitative-{suffix}.svg")
        fig.savefig(output/f"qualitative-{suffix}.pdf")
        plt.close(fig)
    teacher_quality = {}
    if args.phase != "supervised":
        for name,path in paths.items():
            if name == "supervised": continue
            folder = output/f"teacher-{name}"; folder.mkdir(exist_ok=True)
            _,_,teacher_quality[name] = inspect(path,folder,teacher=True)
        fig,axis = plt.subplots(figsize=(6,4.5),constrained_layout=True)
        axis.plot([0,1],[0,1],"--",color="#888888",label="Perfect calibration")
        for name,result in teacher_quality.items():
            bins=[b for b in result["confidence_bins"] if b["count"]]
            axis.plot([b["mean_confidence"] for b in bins],[b["accuracy"] for b in bins],"o-",label=name)
        axis.set(xlabel="Mean confidence in bin",ylabel="Pixel accuracy in bin",title="Post-training teacher reliability | clean validation",xlim=(0,1),ylim=(0,1))
        axis.legend(frameon=False); axis.grid(alpha=0.15)
        fig.savefig(output/"teacher-reliability.png",dpi=250); fig.savefig(output/"teacher-reliability.svg")
        fig.savefig(output/"teacher-reliability.pdf"); plt.close(fig)
    write_json(output/"completed.json",{"status":"completed","phase":args.phase,"split":"val","test_data_accessed":False,
               "source_sha256":{p:file_hash(p) for p in ("scripts/diagnose_models.py","scripts/audit_continuation_data.py",
                    "src/evaluation/diagnostics.py","src/evaluation/metrics.py","src/datasets/pets.py","src/models/unet.py","src/training/engine.py")},
               "checkpoints":{name:{"path":str(path),"epoch":epochs[name],"sha256":file_hash(path)} for name,path in paths.items()},
               "fixed_example_metrics":{name:{sample:values["metrics"] for sample,values in data.items()} for name,data in examples.items()},
               "student_diagnostics":quality,"teacher_diagnostics":teacher_quality})
    print("Validation model diagnostics completed")


if __name__ == "__main__":
    main()
