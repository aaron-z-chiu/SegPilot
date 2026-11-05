import copy

import numpy as np
import pytest
import torch
from PIL import Image

from src.datasets.pets import LabeledPets, UnlabeledPets, map_trimap, validate_manifest
from src.evaluation.metrics import SegmentationMetrics, boundary_counts
from src.losses.segmentation import supervised_loss
from src.models.unet import UNet
from src.training.train import save_checkpoint
from src.utils.runtime import restore_rng, rng_state, seed_everything, writable_path


def manifest():
    train = [f"train_{i}" for i in range(100)]
    return {"train": train, "val": ["validation"], "test": ["test"],
            "official_trainval": train + ["validation"], "official_test": ["test"],
            "budgets": {str(b): {"labeled": train[:b], "unlabeled": train[b:]} for b in (5, 10, 20)}}


def test_nested_split_and_leakage_rejection():
    good = manifest()
    validate_manifest(good)
    bad = copy.deepcopy(good)
    bad["budgets"]["10"]["unlabeled"][0] = "validation"
    with pytest.raises(ValueError):
        validate_manifest(bad)
    bad = copy.deepcopy(good)
    bad["test"] = ["validation"]
    with pytest.raises(ValueError):
        validate_manifest(bad)
    bad = copy.deepcopy(good)
    bad["budgets"]["10"]["labeled"][0] = "train_50"
    bad["budgets"]["10"]["unlabeled"].remove("train_50")
    bad["budgets"]["10"]["unlabeled"].append("train_0")
    with pytest.raises(ValueError):
        validate_manifest(bad)


def test_trimap_mapping_rejects_invalid_labels():
    assert map_trimap(np.array([[1, 2, 3]], dtype=np.uint8)).tolist() == [[0, 1, 2]]
    with pytest.raises(ValueError):
        map_trimap(np.array([[0, 255]]))


def test_unlabeled_never_opens_annotations(tmp_path, monkeypatch):
    directory = tmp_path / "oxford-iiit-pet" / "images"
    directory.mkdir(parents=True)
    Image.new("RGB", (20, 20), "red").save(directory / "pet.jpg")
    original = Image.open
    opened = []
    def guarded(path, *args, **kwargs):
        assert "annotations" not in str(path) and "trimaps" not in str(path)
        opened.append(str(path))
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Image, "open", guarded)
    batch = UnlabeledPets(tmp_path, ["pet"], size=32)[0]
    assert set(batch) == {"weak", "strong", "id"}
    assert batch["weak"].shape == batch["strong"].shape == (3, 32, 32)
    assert len(opened) == 1


def test_mask_resize_and_flip_alignment(tmp_path, monkeypatch):
    directory = tmp_path / "oxford-iiit-pet"
    (directory / "images").mkdir(parents=True)
    (directory / "annotations" / "trimaps").mkdir(parents=True)
    mask = np.tile(np.array([1, 2, 3], dtype=np.uint8), (9, 3))
    Image.fromarray(np.repeat((mask * 70)[:, :, None], 3, axis=2)).save(directory / "images" / "pet.jpg")
    Image.fromarray(mask).save(directory / "annotations" / "trimaps" / "pet.png")
    sample = LabeledPets(tmp_path, ["pet"], size=32)[0]
    assert sample["mask"].dtype == torch.int64
    assert set(sample["mask"].unique().tolist()) == {0, 1, 2}
    augmented = LabeledPets(tmp_path, ["pet"], size=32, augment=True)
    augmented.jitter = lambda image: image
    monkeypatch.setattr("src.datasets.pets.random.random", lambda: 0.0)
    flipped = augmented[0]
    assert torch.equal(flipped["mask"], sample["mask"].flip(1))
    assert torch.equal(flipped["image"], sample["image"].flip(2))


def test_metrics_perfect_and_hand_calculated():
    truth = np.array([[0, 0], [1, 2]])
    metric = SegmentationMetrics()
    metric.update(truth, truth)
    result = metric.compute()
    assert result["miou"] == result["dice"] == result["boundary_f1"] == 1
    metric = SegmentationMetrics()
    metric.update(np.array([[0, 1], [1, 2]]), truth)
    result = metric.compute()
    assert result["per_class_iou"] == [0.5, 0.5, 1.0]
    assert result["miou"] == pytest.approx(2/3)


def test_boundary_tolerance_and_empty_cases():
    target = np.ones((32, 32), dtype=int)
    target[8:24, 8:24] = 0
    shifted = np.roll(target, 1, axis=1)
    counts = boundary_counts(shifted, target, tolerance=2)
    assert counts[0] == counts[1] and counts[2] == counts[3]
    shifted = np.roll(target, 6, axis=1)
    counts = boundary_counts(shifted, target, tolerance=2)
    assert counts[0] < counts[1]
    metric = SegmentationMetrics()
    metric.update(np.ones((32, 32), dtype=int), target)
    assert metric.compute()["boundary_f1"] == 0
    metric = SegmentationMetrics()
    metric.update(np.ones((32, 32), dtype=int), np.ones((32, 32), dtype=int))
    assert metric.compute()["boundary_f1"] == 1


def test_model_loss_gradients_and_odd_shape():
    torch.set_num_threads(2)
    model = UNet(base_channels=8, depth=2)
    x = torch.randn(2, 3, 33, 35)
    target = torch.randint(3, (2, 33, 35))
    output = model(x)
    assert output.shape == (2, 3, 33, 35)
    loss = supervised_loss(output, target)
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters())


def test_checkpoint_and_rng_roundtrip(tmp_path):
    seed_everything(42)
    model = UNet(base_channels=8, depth=2)
    saved = rng_state()
    expected = torch.rand(5)
    path = tmp_path / "last.pt"
    save_checkpoint(path, {"model": model.state_dict(), "rng": saved})
    state = torch.load(path, weights_only=True)
    restore_rng(state["rng"])
    assert torch.equal(torch.rand(5), expected)
    restored = UNet(base_channels=8, depth=2)
    restored.load_state_dict(state["model"])
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters()))


def test_report_output_guard():
    with pytest.raises(ValueError, match="Report"):
        writable_path("Report/result.json")
