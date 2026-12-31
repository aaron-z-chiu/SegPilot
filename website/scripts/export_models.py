"""Export original SegPilot students and record CPU parity without training."""
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import torch

SITE = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = SITE.parent
ASSET_LIMIT = 25 * 1024 * 1024
PRINCIPAL = ("supervised_10_seed42_60ep", "confidence_10_seed42_60ep")
INPUT_DIMS = (1, 3, 256, 256)
MEANS = torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
STDS = torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_records(root):
    manifest_path = root / "results/final/frozen_evaluation_manifest.json"
    manifest = load_json(manifest_path)
    summary = load_json(root / "results/final/summary.json")
    assert len(manifest["checkpoints"]) == 15 and summary["manifest_sha256"] == digest(manifest_path)
    historical = load_json(root / "results/supervised_10_seed42/test.json")
    return {
        **manifest["checkpoints"],
        "supervised_10_seed42": {**historical, "selected_epoch": historical["epoch"]},
    }


def student_class(root):
    spec = importlib.util.spec_from_file_location("segpilot_original_unet", root / "src/models/unet.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.UNet


def publish_json(path, data):
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        handle.write(text.encode("utf-8"))
    Path(handle.name).replace(path)


def tensor_for(rgb):
    resized = np.asarray(Image.fromarray(rgb).resize((256, 256), Image.Resampling.BILINEAR))
    tensor = torch.from_numpy(resized.copy()).permute(2, 0, 1).unsqueeze(0).float().div(255)
    return (tensor - MEANS) / STDS


def prepare_fixtures(data_root, output):
    rng = np.random.default_rng(460)
    fixtures = {
        "random-down-up": rng.integers(0, 256, (423, 113, 3), dtype=np.uint8),
        "random-up-down": rng.integers(0, 256, (105, 371, 3), dtype=np.uint8),
        "identity-size": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "one-pixel-axis": rng.integers(0, 256, (1, 317, 3), dtype=np.uint8),
    }
    # These validation photos stay in ignored local QA storage.
    for name in ("Abyssinian_197", "chihuahua_102"):
        path = data_root / "oxford-iiit-pet/images" / f"{name}.jpg"
        with Image.open(path) as image:
            fixtures[name] = np.asarray(image.convert("RGB")).copy()
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for key, rgb in fixtures.items():
        height, width, _ = rgb.shape
        rgba = np.full((height, width, 4), 255, dtype=np.uint8)
        rgba[:, :, :3] = rgb
        rgba.tofile(output / f"{key}.rgba")
        value = tensor_for(rgb)
        value.numpy().astype("<f4").tofile(output / f"{key}.f32")
        manifest.append({"id": key, "width": width, "height": height})
    publish_json(output / "inputs.json", manifest)
    return fixtures


def export_student(student, record, root, output, fixtures, qa):
    checkpoint_path = root / record["checkpoint"].replace("\\", "/")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = state["config"]
    assert config["image_size"] == 256 and state["epoch"] + 1 == record["selected_epoch"]
    assert config["seed"] == record["seed"] and config["budget"] == record["budget"]
    assert state["split_sha256"] == record["split_sha256"]
    model = student(base_channels=config["base_channels"], depth=config["depth"]).eval()
    model.load_state_dict(state["model"], strict=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    test_results = {}
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        candidate = Path(temp) / output.name
        with torch.inference_mode():
            torch.onnx.export(model, torch.zeros(INPUT_DIMS), candidate, dynamo=False, opset_version=17,
                              input_names=["image"], output_names=["logits"], external_data=False)
        onnx.checker.check_model(candidate, full_check=True)
        assert candidate.stat().st_size < ASSET_LIMIT
        session = ort.InferenceSession(candidate, sess_options=options, providers=["CPUExecutionProvider"])
        assert session.get_inputs()[0].shape == list(INPUT_DIMS)
        assert session.get_outputs()[0].shape == list(INPUT_DIMS)
        for key, rgb in fixtures.items():
            image = tensor_for(rgb)
            start = time.perf_counter()
            with torch.inference_mode():
                reference = model(image).numpy()
            actual = session.run(["logits"], {"image": image.numpy()})[0]
            assert actual.shape == INPUT_DIMS and np.isfinite(actual).all()
            difference = np.abs(reference - actual)
            agreement = float(np.mean(reference.argmax(1) == actual.argmax(1)))
            assert difference.max() <= 0.0005 and agreement >= 0.9999, (key, difference.max(), agreement)
            test_results[key] = {
                "max_abs_logit_error": float(difference.max()), "mask_agreement": agreement,
                "pytorch_and_ort_ms": (time.perf_counter() - start) * 1000,
            }
            reference.astype("<f4").tofile(qa / f"{output.stem}--{key}.f32")
        del session
        os.replace(candidate, output)
    return {"file": output.name, "bytes": output.stat().st_size, "sha256": digest(output),
            "checkpoint_sha256": record["checkpoint_sha256"], "cases": test_results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--principal-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    root = args.root.resolve()
    rows = source_records(root)
    student = student_class(root)
    model_dir = SITE / "public/models"
    qa = SITE / ".qa"
    selection = PRINCIPAL if args.principal_only else (*PRINCIPAL, *(key for key in rows if key not in PRINCIPAL))
    for model_id in selection:
        record = rows[model_id]
        checkpoint_path = root / record["checkpoint"].replace("\\", "/")
        if digest(checkpoint_path) != record["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint checksum differs from the published record: {checkpoint_path}")

    fixtures = prepare_fixtures(args.data_root, qa)
    report_path = qa / "export-validation.json"
    report = {"models": {}, "input_dims": INPUT_DIMS, "opset": 17,
              "fixture_sha256": {key: digest(qa / f"{key}.f32") for key in fixtures},
              "environment": {"platform": platform.platform(), "torch": torch.__version__,
                              "onnx": onnx.__version__, "onnxruntime": ort.__version__,
                              "pillow": Image.__version__, "numpy": np.__version__}}

    prior = load_json(report_path) if report_path.exists() and not args.principal_only else None
    if (prior and prior["environment"] == report["environment"]
            and prior.get("fixture_sha256") == report["fixture_sha256"]):
        for model_id in PRINCIPAL:
            row = prior["models"].get(model_id)
            if row and row["checkpoint_sha256"] == rows[model_id]["checkpoint_sha256"]:
                target = model_dir / row["file"]
                if target.is_file() and digest(target) == row["sha256"] and all(
                    (qa / f"{model_id}--{key}.f32").is_file() for key in fixtures
                ):
                    report["models"][model_id] = row
    for key in selection:
        if key not in report["models"]:
            report["models"][key] = export_student(student, rows[key], root, model_dir / f"{key}.onnx", fixtures, qa)
        print(key, report["models"][key]["bytes"], "bytes; validated", flush=True)
    publish_json(report_path, report)


if __name__ == "__main__":
    main()
