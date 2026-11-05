"""Summarize completed validation runs and render measured convergence/comparisons."""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.utils.runtime import file_hash, writable_path, write_json

METHODS = ("supervised", "confidence", "naive", "threshold")
LABELS = {"supervised": "Supervised", "confidence": "Confidence weighted", "naive": "Naive pseudo-labeling", "threshold": "Fixed threshold"}
LINE_COLORS = {"supervised": "#145da0", "confidence": "#bd5a16", "naive": "#33814c", "threshold": "#8857a4"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_figure(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=250)
    fig.savefig(output / f"{name}.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = writable_path(args.output)
    if (output / "summary.json").exists():
        raise FileExistsError("Analysis already exists; preserve it or choose a new output")
    output.mkdir(parents=True, exist_ok=True)
    records, histories, rows = {}, {}, []
    old_history = read("experiments/supervised_10_seed42/history.json")
    old_best = read("experiments/supervised_10_seed42/best-validation.json")
    for method in args.methods:
        run = Path(f"experiments/{method}_10_seed42_60ep")
        history, summary, best = [read(run / name) for name in ("history.json", "training-summary.json", "best-validation.json")]
        assert summary["status"] == "completed" and len(history) == 60 and not summary["development_smoke"]
        assert summary["optimizer_steps"] == 2220
        checkpoint = Path(f"checkpoints/{method}_10_seed42_60ep/best.pt")
        metadata = read(run / "metadata.json")
        if method != "supervised" and "supervised" in histories:
            assert [r["labeled_order_sha256"] for r in history] == [r["labeled_order_sha256"] for r in histories["supervised"]]
        histories[method] = history
        last10, previous10 = history[-10:], history[-20:-10]
        trend = {"last10_mean_miou": float(np.mean([r["validation"]["miou"] for r in last10])),
                 "previous10_mean_miou": float(np.mean([r["validation"]["miou"] for r in previous10])),
                 "last10_miou_slope_per_epoch": float(np.polyfit([r["epoch"] for r in last10], [r["validation"]["miou"] for r in last10], 1)[0]),
                 "last10_training_loss_change": last10[-1]["supervised_loss"]-last10[0]["supervised_loss"],
                 "last10_validation_loss_change": last10[-1]["validation"]["loss"]-last10[0]["validation"]["loss"],
                 "last_epoch_miou": history[-1]["validation"]["miou"], "best_epoch": best["epoch"],
                 "last_minus_best_miou": history[-1]["validation"]["miou"]-best["miou"]}
        confusion = np.asarray(best["confusion_matrix"])
        counts = confusion.sum(1)
        row = {"method": method, "seed": 42, "budget_percent": 10, "epochs": len(history), "best_epoch": best["epoch"],
               "validation_miou": best["miou"], "validation_dice": best["dice"], "validation_boundary_f1": best["boundary_f1"],
               "validation_loss_at_best": best["loss"], "foreground_iou": best["per_class_iou"][0],
               "background_iou": best["per_class_iou"][1], "boundary_uncertain_iou": best["per_class_iou"][2],
               "foreground_recall": float(confusion[0,0]/counts[0]),
               "training_wall_seconds": summary["training_wall_seconds"], "training_only_seconds": summary["training_only_seconds"],
               "median_training_epoch_seconds_after_warmup": float(np.median([r["training_seconds"] for r in history[1:]])),
               "optimizer_steps": summary["optimizer_steps"], "peak_allocated_gib": summary["peak_allocated_bytes_all_epochs"]/2**30,
               **summary["compute_totals"], "checkpoint_sha256": file_hash(checkpoint), "split_sha256": metadata["split_sha256"]}
        rows.append(row)
        records[method] = {"summary": row, "best_validation": best, "epoch20": history[19], "last_epoch": history[-1], "trend": trend}
        if method != "supervised":
            pseudo = [r["pseudo_labels"] for r in history]
            records[method]["pseudo_diagnostics"] = {"first_active_epoch": next(r["epoch"] for r in history if r["pseudo_labels"]["unlabeled_images"]),
                "early_active_coverage": [r["coverage"] for r in pseudo if r["unlabeled_images"]][:5],
                "last10_mean_coverage": float(np.mean([r["coverage"] for r in pseudo[-10:]])),
                "last10_mean_confidence": float(np.mean([r["mean_confidence"] for r in pseudo[-10:]])),
                "last10_mean_effective_weight": float(np.mean([r["effective_weight"] for r in pseudo[-10:]])),
                "last10_mean_unsupervised_loss": float(np.mean([r["loss"] for r in pseudo[-10:]]))}
        # Export the actual per-epoch observations; missing warmup diagnostics stay empty.
        csv_rows = []
        for r in history:
            entry = {"epoch": r["epoch"], "train_loss": r["train_loss"], "supervised_loss": r["supervised_loss"],
                     "validation_loss": r["validation"]["loss"], "validation_miou": r["validation"]["miou"],
                     "validation_dice": r["validation"]["dice"], "validation_boundary_f1": r["validation"]["boundary_f1"],
                     "foreground_iou": r["validation"]["per_class_iou"][0], "background_iou": r["validation"]["per_class_iou"][1],
                     "boundary_uncertain_iou": r["validation"]["per_class_iou"][2], "learning_rate": r["learning_rate"],
                     "training_seconds": r["training_seconds"], "epoch_seconds": r["epoch_seconds"],
                     "peak_allocated_bytes": r["peak_allocated_bytes"], "peak_reserved_bytes": r["peak_reserved_bytes"],
                     "labeled_order_sha256": r["labeled_order_sha256"], **r["compute"]}
            if method != "supervised":
                entry.update({f"pseudo_{key}": value for key,value in r["pseudo_labels"].items()})
            csv_rows.append(entry)
        with (output / f"{method}-epochs.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
            writer.writeheader(); writer.writerows(csv_rows)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
    if "supervised" in histories:
        history = histories["supervised"]
        epochs = [r["epoch"] for r in history]
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
        axes[0,0].plot(epochs, [r["train_loss"] for r in history], label="Training (augmented)", color="#145da0")
        axes[0,0].plot(epochs, [r["validation"]["loss"] for r in history], label="Validation", color="#bd5a16")
        axes[0,0].set(title="Supervised objective", xlabel="Epoch", ylabel="CE + 0.5 soft Dice loss")
        axes[0,1].plot(epochs, [r["validation"]["miou"] for r in history], label="mIoU", color="#145da0")
        axes[0,1].plot(epochs, [r["validation"]["dice"] for r in history], label="Macro Dice", color="#bd5a16")
        axes[0,1].plot([r["epoch"] for r in old_history], [r["validation"]["miou"] for r in old_history], "--", label="Original 20-epoch schedule mIoU", color="#777777")
        axes[0,1].set(title="Validation overlap metrics", xlabel="Epoch", ylabel="Score", ylim=(0,1))
        axes[1,0].plot(epochs, [r["validation"]["boundary_f1"] for r in history], color="#33814c", label="Foreground-contour F1 (2 px)")
        axes[1,0].set(title="Validation Boundary F1", xlabel="Epoch", ylabel="Score", ylim=(0,1))
        axes[1,1].plot(epochs, [r["learning_rate"] for r in history], color="#8857a4", label="T_max = 60")
        axes[1,1].set(title="Optimizer learning rate", xlabel="Epoch", ylabel="Learning rate")
        for axis in axes.ravel():
            axis.axvline(20, color="#999999", linestyle=":", linewidth=1)
            axis.grid(alpha=0.15); axis.legend(frameon=False, fontsize=8)
        save_figure(fig, output, "supervised-convergence")
    for metric, label in (("miou","mIoU"),("dice","Macro Dice"),("boundary_f1","Foreground-contour Boundary F1")):
        fig, axis = plt.subplots(figsize=(7.5, 4.3), constrained_layout=True)
        for method, history in histories.items():
            axis.plot([r["epoch"] for r in history], [r["validation"][metric] for r in history], label=LABELS[method], color=LINE_COLORS[method])
        axis.set(xlabel="Epoch", ylabel=label, title=f"Validation {label} | 10% labels, seed 42", ylim=(0,1))
        axis.grid(alpha=0.15); axis.legend(frameon=False)
        save_figure(fig, output, f"validation-{metric}-comparison")
    semi = {m:h for m,h in histories.items() if m != "supervised"}
    if semi:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.7), constrained_layout=True)
        for method, history in semi.items():
            for axis, key, title in zip(axes, ("coverage","mean_confidence","effective_weight"), ("Selected pixel coverage","Mean teacher confidence","Mean effective pixel weight")):
                values = [r["pseudo_labels"][key] if r["pseudo_labels"][key] is not None else np.nan for r in history]
                axis.plot([r["epoch"] for r in history], values, label=LABELS[method], color=LINE_COLORS[method])
                axis.set(xlabel="Epoch", ylabel="Fraction", title=title, ylim=(0,1)); axis.grid(alpha=0.15)
        axes[0].legend(frameon=False, fontsize=8)
        save_figure(fig, output, "pseudo-confidence-coverage")
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), constrained_layout=True)
        for method, history in histories.items():
            axes[0].plot([r["epoch"] for r in history], [r["supervised_loss"] for r in history], label=LABELS[method], color=LINE_COLORS[method])
            if method != "supervised":
                values = [r["pseudo_labels"]["loss"] if r["pseudo_labels"]["loss"] is not None else np.nan for r in history]
                axes[1].plot([r["epoch"] for r in history], values, label=LABELS[method], color=LINE_COLORS[method])
        axes[0].set(xlabel="Epoch", ylabel="Loss", title="Supervised objective (augmented labels)")
        axes[1].set(xlabel="Epoch", ylabel="All-pixel normalized loss", title="Unsupervised objective before ramp weight")
        for axis in axes:
            axis.grid(alpha=0.15); axis.legend(frameon=False, fontsize=8)
        save_figure(fig, output, "supervised-unsupervised-losses")
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    header = "| Method | Best epoch | Val mIoU | Val Dice | Val BF1 | Updates | Wall seconds | Peak GiB |\n|---|---:|---:|---:|---:|---:|---:|---:|\n"
    table = header + "".join(f"| {LABELS[r['method']]} | {r['best_epoch']} | {r['validation_miou']:.6f} | {r['validation_dice']:.6f} | {r['validation_boundary_f1']:.6f} | {r['optimizer_steps']} | {r['training_wall_seconds']:.2f} | {r['peak_allocated_gib']:.3f} |\n" for r in rows)
    (output / "summary-table.md").write_text(table, encoding="utf-8")
    result = {"protocol": "continuation_20261104_fixed_labeled_updates", "single_seed_preliminary": True,
              "official_test_accessed": False, "original_20epoch_best_validation": old_best, "methods": records}
    if "supervised" in records:
        result["supervised_changes"] = {"best60_minus_original20_miou": records["supervised"]["best_validation"]["miou"]-old_best["miou"],
            "best60_minus_its_epoch20_miou": records["supervised"]["best_validation"]["miou"]-records["supervised"]["epoch20"]["validation"]["miou"]}
    if "supervised" in records and "confidence" in records:
        result["confidence_vs_supervised"] = {"validation_miou_difference": records["confidence"]["best_validation"]["miou"]-records["supervised"]["best_validation"]["miou"],
            "wall_time_ratio": records["confidence"]["summary"]["training_wall_seconds"]/records["supervised"]["summary"]["training_wall_seconds"],
            "interpretation_limit": "Matched labeled updates, not compute or views; single seed; no unique causal attribution."}
    write_json(output / "summary.json", result)
    result_folder = writable_path(Path("results/continuation_20261104") / output.name)
    result_folder.mkdir(parents=True, exist_ok=True)
    if (result_folder / "summary.json").exists():
        raise FileExistsError("Machine-readable analysis already exists")
    for file in [output/"summary.json", output/"summary.csv", output/"summary-table.md", *output.glob("*-epochs.csv")]:
        shutil.copyfile(file, result_folder/file.name)
    write_json(output/"analysis-provenance.json", {"script_sha256":file_hash(__file__),
               "protocol_sha256":file_hash("docs/CONTINUATION_PROTOCOL.md"), "results_directory":str(result_folder)})
    print(table)


if __name__ == "__main__":
    main()
