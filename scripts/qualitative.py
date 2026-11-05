"""Select validation examples by measured per-image mIoU, including failures."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import torch

from src.datasets.pets import LabeledPets, MEAN, STD, load_manifest
from src.evaluation.metrics import SegmentationMetrics
from src.models.unet import UNet
from src.training.engine import make_loader
from src.utils.runtime import file_hash, seed_everything, writable_path, write_json


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    config = state["config"]
    if file_hash(config["split_file"]) != state["split_sha256"]:
        raise ValueError("Split changed")
    seed_everything(config["seed"])
    output = writable_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device(config["device"])
    model = UNet(base_channels=config["base_channels"], depth=config["depth"]).to(device).eval()
    model.load_state_dict(state["model"])
    ids = load_manifest(config["split_file"])["val"]
    dataset = LabeledPets(config["data_root"], ids, config["image_size"])
    scores = []
    for batch in make_loader(dataset, config):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config["amp"] and device.type == "cuda"):
            predictions = model(batch["image"].to(device)).argmax(1).cpu().numpy()
        for sample, prediction, target in zip(batch["id"], predictions, batch["mask"].numpy()):
            metric = SegmentationMetrics()
            metric.update(prediction, target)
            scores.append({"id": sample, **metric.compute()})
    scores.sort(key=lambda row: row["miou"])
    write_json(output / "validation-per-image.json", scores)
    indices = [0, 1, len(scores)//2-1, len(scores)//2, len(scores)-2, len(scores)-1]
    selected = [scores[i] for i in indices]
    colors = np.array([[219, 115, 36], [39, 63, 88], [244, 211, 82]], dtype=np.uint8)
    fig, axes = plt.subplots(6, 3, figsize=(9, 16), constrained_layout=True)
    for row, score in enumerate(selected):
        sample = dataset[ids.index(score["id"])]
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config["amp"] and device.type == "cuda"):
            prediction = model(sample["image"][None].to(device)).argmax(1)[0].cpu().numpy()
        image = sample["image"].permute(1, 2, 0).numpy() * np.array(STD) + np.array(MEAN)
        for axis in axes[row]:
            axis.axis("off")
        axes[row, 0].imshow(np.clip(image, 0, 1))
        axes[row, 0].set_title(score["id"], fontsize=9)
        axes[row, 1].imshow(colors[sample["mask"].numpy()])
        axes[row, 1].set_title("Ground truth")
        axes[row, 2].imshow(colors[prediction])
        axes[row, 2].set_title(f"Prediction | mIoU {score['miou']:.3f}")
    fig.suptitle("Validation examples: lowest, middle, and highest per-image mIoU", fontsize=12)
    fig.legend(handles=[Patch(color=c/255, label=name) for c, name in zip(colors, ("Foreground", "Background", "Boundary"))],
               loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(output / "validation-examples.png", dpi=180)
    plt.close(fig)
    write_json(output / "example-selection.json", {"split": "val", "selection": "two lowest, two middle, two highest per-image mIoU",
               "checkpoint_sha256": file_hash(args.checkpoint), "samples": selected})


if __name__ == "__main__":
    main()
