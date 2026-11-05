"""Plot measured training history without inventing missing experiments."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.utils.runtime import writable_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    history = json.loads((Path(args.run) / "history.json").read_text())
    output = writable_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    axes[0].plot(epochs, [row["train_loss"] for row in history], color="#145da0")
    axes[0].set(xlabel="Epoch", ylabel="Training loss", title="Training objective")
    for key, label, color in (("miou", "mIoU", "#145da0"), ("dice", "Dice", "#d57417"), ("boundary_f1", "Boundary F1", "#34854b")):
        axes[1].plot(epochs, [row["validation"][key] for row in history], label=label, color=color)
    axes[1].set(xlabel="Epoch", ylabel="Score", ylim=(0, 1), title="Validation metrics")
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=0.15)
    fig.savefig(output / "learning-curves.png", dpi=240)
    fig.savefig(output / "learning-curves.svg")
    plt.close(fig)


if __name__ == "__main__":
    main()
