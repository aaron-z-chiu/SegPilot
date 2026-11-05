import argparse
from pathlib import Path

import torch

from src.datasets.pets import LabeledPets, load_manifest
from src.models.unet import UNet
from src.training.engine import evaluate, make_loader
from src.utils.runtime import file_hash, seed_everything, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if file_hash(config["split_file"]) != checkpoint["split_sha256"]:
        raise ValueError("Split differs from training")
    seed_everything(config["seed"])
    manifest = load_manifest(config["split_file"])
    dataset = LabeledPets(config["data_root"], manifest[args.split], config["image_size"])
    device = torch.device(config["device"])
    model = UNet(base_channels=config["base_channels"], depth=config["depth"]).to(device)
    model.load_state_dict(checkpoint["model"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    result = evaluate(model, make_loader(dataset, config), device, config["amp"],
                      loss_kwargs={"dice_weight": config["dice_weight"], "boundary_weight": config["boundary_weight"]})
    result.update({"split": args.split, "epoch": checkpoint["epoch"]+1, "seed": config["seed"],
                   "budget": config["budget"], "method": config["method"],
                   "checkpoint": str(Path(args.checkpoint)), "checkpoint_sha256": file_hash(args.checkpoint),
                   "split_sha256": checkpoint["split_sha256"],
                   "development_smoke": config.get("development_smoke", False),
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else 0})
    write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
