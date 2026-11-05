"""Render annotated training samples to inspect RGB/mask alignment."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.datasets.pets import LabeledPets, MEAN, STD, load_manifest
from src.utils.runtime import writable_path


def main():
    ids = load_manifest("data/splits/pets_split2026_labels42.json")["budgets"]["10"]["labeled"][:4]
    dataset = LabeledPets("data", ids)
    colors = np.array([[219, 115, 36], [39, 63, 88], [244, 211, 82]], dtype=np.uint8)
    fig, axes = plt.subplots(2, 4, figsize=(10, 5), constrained_layout=True)
    for column, sample in enumerate(dataset):
        rgb = sample["image"].permute(1, 2, 0).numpy()*np.array(STD) + np.array(MEAN)
        axes[0, column].imshow(np.clip(rgb, 0, 1))
        axes[0, column].set_title(sample["id"], fontsize=8)
        axes[1, column].imshow(colors[sample["mask"].numpy()])
        axes[1, column].set_title("Foreground / background / uncertain", fontsize=7)
    for axis in axes.ravel():
        axis.axis("off")
    output = writable_path("figures/data-preview.png")
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
