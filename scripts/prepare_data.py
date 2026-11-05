"""Create fixed splits and validate every official image/trimap pair."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.datasets.pets import validate_manifest
from src.utils.runtime import file_hash, write_json


def records(path):
    return [line.split() for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data")
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--label-seed", type=int, default=42)
    args = parser.parse_args()
    root = Path(args.root) / "oxford-iiit-pet"
    trainfile, testfile = [root / "annotations" / f"{split}.txt" for split in ("trainval", "test")]
    source, test_rows = records(trainfile), records(testfile)
    ids, breeds = [row[0] for row in source], [int(row[1]) for row in source]
    train, val = train_test_split(ids, test_size=0.2, random_state=args.split_seed, stratify=breeds)
    train, val = sorted(train), sorted(val)
    order = np.random.default_rng(args.label_seed).permutation(train).tolist()
    manifest = {"split_seed": args.split_seed, "label_seed": args.label_seed,
                "train": train, "val": val, "test": [row[0] for row in test_rows],
                "official_trainval": ids, "official_test": [row[0] for row in test_rows],
                "official_list_sha256": {"trainval": file_hash(trainfile), "test": file_hash(testfile)},
                "budgets": {str(b): {"labeled": order[:int(len(order)*b/100)],
                                     "unlabeled": order[int(len(order)*b/100):]} for b in (5, 10, 20)}}
    validate_manifest(manifest)
    pixels = np.zeros(3, dtype=np.int64)
    for sample in tqdm(ids + manifest["test"], desc="Auditing image/mask format (not training)"):
        with Image.open(root / "images" / f"{sample}.jpg") as image:
            image.load()
            size = image.size
        with Image.open(root / "annotations" / "trimaps" / f"{sample}.png") as mask:
            values = np.asarray(mask)
            if mask.size != size or not np.isin(values, [1, 2, 3]).all():
                raise ValueError(f"Invalid annotation for {sample}")
            pixels += np.bincount(values.ravel(), minlength=4)[1:4]
    output = Path("data/splits") / f"pets_split{args.split_seed}_labels{args.label_seed}.json"
    write_json(output, manifest)
    write_json("experiments/dataset-audit.json", {
        "official_trainval": len(ids), "training": len(train), "validation": len(val),
        "official_test": len(manifest["test"]), "audited_pairs": len(ids) + len(manifest["test"]),
        "label_counts": {b: len(v["labeled"]) for b, v in manifest["budgets"].items()},
        "original_pixel_counts_1_2_3": pixels.tolist(), "split_file": str(output),
        "split_sha256": file_hash(output), "status": "passed"})
    print(f"Validated manifest: {output}")


if __name__ == "__main__":
    main()
