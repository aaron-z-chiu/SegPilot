"""Audit train/validation preprocessing and render six fixed validation diagnostics."""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as TF

from src.datasets.pets import LabeledPets, UnlabeledPets, MEAN, STD, image_tensor, load_manifest, map_trimap
from src.evaluation.metrics import SegmentationMetrics
from src.models.unet import UNet
from src.utils.runtime import file_hash, seed_everything, writable_path, write_json

SAMPLES = ["Abyssinian_197", "Russian_Blue_139", "pomeranian_164", "chihuahua_102", "keeshond_175", "Russian_Blue_183"]
COLORS = np.array([[219, 115, 36], [39, 63, 88], [244, 211, 82]], dtype=np.uint8)
CLASS_NAMES = ("Foreground", "Background", "Boundary / uncertain")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="figures/continuation_20261104/data-audit")
    args = parser.parse_args()
    output = writable_path(args.output)
    if (output / "audit.json").exists():
        raise FileExistsError("Choose a new audit output; preserve the previous evidence")
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path("checkpoints/supervised_10_seed42/best.pt")
    state = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    config = state["config"]
    assert file_hash(config["split_file"]) == state["split_sha256"]
    manifest = load_manifest(config["split_file"])
    assert set(SAMPLES) <= set(manifest["val"])
    seed_everything(42)
    root = Path(config["data_root"]) / "oxford-iiit-pet"
    ids = manifest["train"] + manifest["val"]
    dataset = LabeledPets(config["data_root"], ids, config["image_size"])
    audited, min_size, max_size, unique_raw = 0, [10**9, 10**9], [0, 0], set()
    # Do not access the official test images or masks in this continuation audit.
    for i, sample in enumerate(ids):
        with Image.open(root / "images" / f"{sample}.jpg") as source:
            original_size = source.size
            rgb = source.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
        with Image.open(root / "annotations" / "trimaps" / f"{sample}.png") as source:
            assert source.size == original_size
            raw = np.asarray(source)
            assert np.isin(raw, [1, 2, 3]).all()
            unique_raw.update(np.unique(raw).tolist())
            nearest = source.resize((256, 256), Image.Resampling.NEAREST)
        actual = dataset[i]
        assert torch.equal(actual["image"], image_tensor(rgb))
        assert torch.equal(actual["mask"], map_trimap(nearest))
        restored_rgb = actual["image"].permute(1, 2, 0).numpy()*np.array(STD) + np.array(MEAN)
        assert np.max(np.abs(restored_rgb - np.asarray(rgb)/255)) < 2e-7
        assert actual["image"].dtype == torch.float32 and actual["mask"].dtype == torch.int64
        for axis in range(2):
            min_size[axis] = min(min_size[axis], original_size[axis])
            max_size[axis] = max(max_size[axis], original_size[axis])
        audited += 1
        if audited % 500 == 0:
            print(f"Verified {audited}/{len(ids)} train/validation pairs", flush=True)
    # Force spatial augmentation independently of photometric augmentation.
    original_random = random.random
    for flip in (False, True):
        augmented = LabeledPets(config["data_root"], SAMPLES, augment=True)
        augmented.jitter = lambda image: image
        image_only = UnlabeledPets(config["data_root"], SAMPLES)
        image_only.weak = image_only.strong = lambda image: image
        random.random = lambda: 0.0 if flip else 1.0
        try:
            for i, sample in enumerate(SAMPLES):
                reference = dataset[ids.index(sample)]
                transformed, unlabeled = augmented[i], image_only[i]
                expected_image = reference["image"].flip(2) if flip else reference["image"]
                expected_mask = reference["mask"].flip(1) if flip else reference["mask"]
                assert torch.equal(transformed["image"], expected_image)
                assert torch.equal(transformed["mask"], expected_mask)
                assert torch.equal(unlabeled["weak"], expected_image)
                assert torch.equal(unlabeled["strong"], expected_image)
                assert "mask" not in unlabeled
        finally:
            random.random = original_random
    model = UNet(base_channels=config["base_channels"], depth=config["depth"]).cuda().eval()
    model.load_state_dict(state["model"])
    rows = []
    for sample in SAMPLES:
        with Image.open(root / "images" / f"{sample}.jpg") as source:
            original = source.convert("RGB")
        with Image.open(root / "annotations" / "trimaps" / f"{sample}.png") as source:
            raw_mask = np.asarray(source).copy()
        data = dataset[ids.index(sample)]
        resized = np.clip(data["image"].permute(1, 2, 0).numpy()*np.array(STD)+np.array(MEAN), 0, 1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = model(data["image"][None].cuda()).argmax(1)[0].cpu().numpy()
        target = data["mask"].numpy()
        metric = SegmentationMetrics()
        metric.update(prediction, target)
        rows.append({"id": sample, "original_size": list(original.size), "raw_labels": np.unique(raw_mask).tolist(), **metric.compute()})
        fig, axes = plt.subplots(1, 6, figsize=(18, 3.6), constrained_layout=True)
        views = [original, COLORS[raw_mask-1], COLORS[target],
                 0.6*resized+0.4*COLORS[target]/255, COLORS[prediction], 0.6*resized+0.4*COLORS[prediction]/255]
        titles = ["Original RGB", "Raw trimap (native size)", "Nearest-neighbor trimap (256)",
                  "Annotation overlay (256)", f"Baseline ep{state['epoch']+1} prediction", "Prediction overlay (256)"]
        for axis, view, title in zip(axes, views, titles):
            axis.imshow(view, interpolation="nearest")
            axis.set_title(title, fontsize=9)
            axis.axis("off")
        fig.suptitle(f"{sample} | fixed validation sample | mIoU {rows[-1]['miou']:.3f}", fontsize=12)
        fig.legend(handles=[Patch(color=c/255, label=n) for c, n in zip(COLORS, CLASS_NAMES)],
                   loc="outside lower center", ncols=3, frameon=False)
        fig.savefig(output / f"{sample}.png", dpi=180)
        fig.savefig(output / f"{sample}.svg")
        plt.close(fig)
    write_json(output / "audit.json", {"status": "passed", "train_validation_pairs": audited,
               "minimum_native_width_height": min_size, "maximum_native_width_height": max_size,
               "raw_label_values": sorted(unique_raw), "mapping": {"1": "foreground=0", "2": "background=1", "3": "not classified -> boundary/uncertain=2"},
               "split_sha256": state["split_sha256"], "checkpoint_sha256": file_hash(checkpoint_path),
               "spatial_checks": "forced flip/no-flip; exact labeled and weak/strong geometry; normalization roundtrip",
               "test_data_accessed": False, "samples": rows,
               "defects_found": [], "remaining_uncertainty": "Annotation quality and resizing information loss are not proven correct by array alignment; no human ground-truth reannotation was performed."})
    print("Data audit passed", flush=True)


if __name__ == "__main__":
    main()
