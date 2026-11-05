"""Explicitly separate annotated and image-only datasets."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as TF

CLASSES = ("foreground", "background", "boundary")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def map_trimap(mask):
    values = np.asarray(mask, dtype=np.int64)
    if not np.isin(values, [1, 2, 3]).all():
        raise ValueError("Trimap must contain original labels 1, 2, 3 only")
    return torch.from_numpy(values.copy() - 1).long()


def image_tensor(image):
    return TF.normalize(TF.to_tensor(image), MEAN, STD)


def validate_manifest(manifest):
    train, val, test = [manifest[key] for key in ("train", "val", "test")]
    for ids in (train, val, test):
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate sample IDs")
    if set(train) & set(val) or set(train) & set(test) or set(val) & set(test):
        raise ValueError("Training/validation/test overlap")
    if set(train) | set(val) != set(manifest["official_trainval"]):
        raise ValueError("Train/validation do not partition official trainval")
    if set(test) != set(manifest["official_test"]):
        raise ValueError("Test membership differs from official test")
    previous = set()
    for budget in ("5", "10", "20"):
        labeled = manifest["budgets"][budget]["labeled"]
        unlabeled = manifest["budgets"][budget]["unlabeled"]
        if len(labeled) != len(set(labeled)) or len(unlabeled) != len(set(unlabeled)):
            raise ValueError("Duplicate training subset IDs")
        if len(labeled) != int(len(train) * int(budget) / 100):
            raise ValueError("Incorrect labeled budget")
        if set(labeled) & set(unlabeled) or set(labeled) | set(unlabeled) != set(train):
            raise ValueError("Labeled/unlabeled subsets must partition training only")
        if not previous <= set(labeled):
            raise ValueError("Labeled subsets must be nested")
        previous = set(labeled)


def load_manifest(path):
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_manifest(manifest)
    return manifest


class LabeledPets(Dataset):
    def __init__(self, root, ids, size=256, augment=False):
        self.root, self.ids = Path(root) / "oxford-iiit-pet", list(ids)
        self.size, self.augment = size, augment
        self.jitter = ColorJitter(0.2, 0.2, 0.2, 0.05)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        sample = self.ids[index]
        with Image.open(self.root / "images" / f"{sample}.jpg") as image:
            image = image.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
        with Image.open(self.root / "annotations" / "trimaps" / f"{sample}.png") as mask:
            mask = mask.resize((self.size, self.size), Image.Resampling.NEAREST)
        if self.augment:
            if random.random() < 0.5:
                image, mask = TF.hflip(image), TF.hflip(mask)
            image = self.jitter(image)
        return {"image": image_tensor(image), "mask": map_trimap(mask), "id": sample}


class UnlabeledPets(Dataset):
    """No annotation paths are constructed or accessed by this dataset."""
    def __init__(self, root, ids, size=256):
        self.image_dir = Path(root) / "oxford-iiit-pet" / "images"
        self.ids, self.size = list(ids), size
        self.weak = ColorJitter(0.1, 0.1, 0.1, 0.02)
        self.strong = ColorJitter(0.4, 0.4, 0.4, 0.1)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        sample = self.ids[index]
        with Image.open(self.image_dir / f"{sample}.jpg") as image:
            image = image.convert("RGB").resize((self.size, self.size), Image.Resampling.BILINEAR)
        if random.random() < 0.5:
            image = TF.hflip(image)
        return {"weak": image_tensor(self.weak(image)), "strong": image_tensor(self.strong(image)), "id": sample}


def datasets_from_manifest(config):
    manifest = load_manifest(config["split_file"])
    budget = manifest["budgets"][str(config["budget"]) ]
    args = (config["data_root"],)
    return (LabeledPets(*args, budget["labeled"], config["image_size"], augment=True),
            LabeledPets(*args, manifest["val"], config["image_size"]),
            UnlabeledPets(*args, budget["unlabeled"], config["image_size"]))
