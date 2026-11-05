"""Export clean-validation teacher diagnostics using cached measurements only."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scripts.summarize_research import REPORT, LABELS, COLORS, METHOD_ORDER, VARIANT_ORDER, VARIANT_COLORS, savefig, table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--diagnostics", required=True)
    parser.add_argument("--prefix", default="core_teacher")
    args = parser.parse_args()
    completed = json.loads((Path(args.diagnostics) / "completed.json").read_text())
    assert completed["split"] == "val" and not completed["test_data_accessed"]
    results = completed["teacher_diagnostics"]
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.65), constrained_layout=True)
    axes[0].plot([0, 1], [0, 1], "--", color="#888888", linewidth=1)
    rows, class_rows = [], []
    order=[m for m in METHOD_ORDER if m in results]+[v for v in VARIANT_ORDER if v in results]
    order += [name for name in results if name not in order]
    for name in order:
        result=results[name]
        label = LABELS.get(name, {"default":"Default", "tau06":"Threshold 0.6", "band2":"Band CE x2"}.get(name, name.replace("_", " ").title()))
        color = COLORS.get(name,VARIANT_COLORS.get(name))
        bins = [b for b in result["confidence_bins"] if b["count"]]
        axes[0].plot([b["mean_confidence"] for b in bins], [b["accuracy"] for b in bins], "o-", markersize=3, label=label, color=color)
        classes = result["classes"]
        axes[1].plot(range(3), [c["selected_accuracy_of_predicted_class"] for c in classes], "o-", markersize=4, label=label, color=color)
        rows.append([label, f"{result['selected_coverage']:.4f}", f"{result['selected_pixel_accuracy']:.4f}", f"{result['ece_10_bins']:.4f}"])
        for c in classes:
            class_rows.append([label, {"foreground": "Foreground", "background": "Background", "boundary_uncertain": "Uncertain"}[c["class"]], f"{c['coverage_of_predicted_class']:.4f}", f"{c['selected_accuracy_of_predicted_class']:.4f}", f"{c['selected_fraction_of_truth_class']:.4f}"])
    axes[0].set(xlabel="Mean confidence in bin", ylabel="Pixel accuracy in bin", xlim=(0.3, 1), ylim=(0, 1))
    axes[1].set(xticks=range(3), xticklabels=["Foreground", "Background", "Uncertain"], ylabel="Selected-target accuracy", ylim=(0, 1))
    for axis in axes:
        axis.grid(alpha=0.15)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=6)
    savefig(fig, args.prefix)
    table(args.prefix, "lrrr", ["Teacher", "Coverage", "Accuracy", "ECE"], rows)
    table(args.prefix + "_classes", "llrrr", ["Teacher", "Predicted class", "Coverage", "Accuracy", "Truth coverage"], class_rows)
    print(f"Exported {len(results)} teacher diagnostics from cached clean validation")


if __name__ == "__main__":
    main()
