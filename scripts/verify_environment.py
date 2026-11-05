"""Verify imports, real CUDA training, checkpoints, and Windows worker spawning."""
import importlib
import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="experiments", help="New evidence directory; existing verification files are preserved")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = Path(args.output_dir).resolve()
    out.relative_to(root)
    if any((out / name).exists() for name in ("environment.json", "environment-check.pt")):
        raise FileExistsError("Preserve existing environment evidence; choose a new --output-dir")
    packages = {
        "torch": "torch", "torchvision": "torchvision", "numpy": "numpy",
        "scipy": "scipy", "sklearn": "scikit-learn", "PIL": "Pillow",
        "cv2": "opencv-python", "matplotlib": "matplotlib", "pandas": "pandas",
        "tqdm": "tqdm", "yaml": "PyYAML", "tensorboard": "tensorboard", "pytest": "pytest",
    }
    versions = {}
    for module, distribution in packages.items():
        importlib.import_module(module)
        versions[distribution] = importlib.metadata.version(distribution)
    assert torch.cuda.is_available(), "CUDA is required for the initial environment verification"
    torch.manual_seed(42)
    device = torch.device("cuda")
    x = torch.randn(4, 3, 32, 32, device=device)
    assert torch.isfinite(x @ x.transpose(-1, -2)).all()
    net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv2d(8, 3, 1)).to(device)
    opt = torch.optim.AdamW(net.parameters())
    before = net[0].weight.detach().clone()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = net(x).square().mean()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    opt.step()
    assert not torch.equal(before, net[0].weight)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "environment-check.pt"
    torch.save({"model": net.state_dict(), "optimizer": opt.state_dict()}, checkpoint)
    restored = torch.load(checkpoint, map_location=device, weights_only=True)
    net.load_state_dict(restored["model"])
    opt.load_state_dict(restored["optimizer"])
    checkpoint.unlink()
    loader = DataLoader(TensorDataset(torch.arange(12)), batch_size=3, num_workers=2,
                        multiprocessing_context="spawn")
    assert torch.equal(torch.cat([batch[0] for batch in loader]), torch.arange(12))
    torch.cuda.synchronize()
    props = torch.cuda.get_device_properties(0)
    evidence = {
        "status": "passed", "python": sys.version, "executable": sys.executable,
        "platform": platform.platform(), "architecture": platform.machine(),
        "gpu": props.name, "gpu_memory_bytes": props.total_memory,
        "compute_capability": list(torch.cuda.get_device_capability()),
        "torch_cuda": torch.version.cuda, "torch_arch_list": torch.cuda.get_arch_list(),
        "nvidia_smi": subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                              "--format=csv,noheader"], text=True).strip(),
        "versions": versions, "gpu_step_loss": float(loss.detach()),
        "checks": ["imports", "cuda_tensor_ops", "bfloat16_forward", "finite_backward",
                   "optimizer_step", "checkpoint_roundtrip", "spawn_dataloader_two_workers"],
    }
    (out / "environment.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
