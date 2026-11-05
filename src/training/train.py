"""Configuration-driven training with epoch-boundary deterministic resumption."""
import argparse
import hashlib
import json
import subprocess
import time
import zipfile
from pathlib import Path

import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from src.datasets.pets import datasets_from_manifest
from src.losses.segmentation import supervised_loss
from src.methods.pseudo import EMATeacher, pseudo_label_loss
from src.models.unet import UNet
from src.training.engine import evaluate, make_loader
from src.utils.runtime import file_hash, restore_rng, rng_state, seed_everything, writable_path, write_json


def save_checkpoint(path, state):
    path = writable_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def capture_sources(output):
    files = sorted([p for folder in ("src", "scripts", "configs", "tests", "docs")
                    for p in Path(folder).rglob("*") if p.is_file() and p.suffix in (".py", ".yaml", ".ps1", ".md")]
                   + [Path("requirements-lock.txt"), Path("README.md"), Path("AGENTS.md")])
    with zipfile.ZipFile(output / "source.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, file.as_posix())
    return {file.as_posix(): file_hash(file) for file in files}


def train(config_path, resume=None, stop_after=None):
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if config["method"] not in ("supervised", "naive", "threshold", "confidence"):
        raise ValueError("Unknown method")
    seed_everything(config["seed"])
    device = torch.device(config["device"])
    if device.type == "cuda":
        evidence = json.loads(Path("experiments/environment.json").read_text())
        if evidence["status"] != "passed" or not torch.cuda.is_available():
            raise RuntimeError("Run scripts/verify_environment.py before training")
    run_dir, checkpoint_dir = writable_path(config["run_dir"]), writable_path(config["checkpoint_dir"])
    if not resume and any(path.exists() for path in (run_dir / "history.json", run_dir / "config.yaml", checkpoint_dir / "last.pt")):
        raise FileExistsError("Run already exists; resume it or use a new run_dir/checkpoint_dir")
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    labeled, validation, unlabeled = datasets_from_manifest(config)
    generator = torch.Generator().manual_seed(config["seed"])
    unlabeled_generator = torch.Generator().manual_seed(config["seed"] + 10000)
    train_loader = make_loader(labeled, config, shuffle=True, generator=generator)
    val_loader = make_loader(validation, config)
    model = UNet(base_channels=config["base_channels"], depth=config["depth"]).to(device)
    teacher = EMATeacher(model, config.get("ema_decay", 0.99)) if config["method"] != "supervised" else None
    unlabeled_loader = make_loader(unlabeled, config, shuffle=True, generator=unlabeled_generator) if teacher else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    scaler = torch.amp.GradScaler("cuda", enabled=False)  # bfloat16 does not need loss scaling.
    history, start_epoch, best, bad_epochs, elapsed_before = [], 0, -1.0, 0, 0.0
    split_hash = file_hash(config["split_file"])
    if resume:
        state = torch.load(resume, map_location=device, weights_only=True)
        if state["config"] != config or state["split_sha256"] != split_hash:
            raise ValueError("Resume configuration or split changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        if teacher:
            teacher.model.load_state_dict(state["teacher"])
            unlabeled_generator.set_state(state["unlabeled_loader_rng"].cpu())
        history, best, bad_epochs = state["history"], state["best"], state["bad_epochs"]
        start_epoch, elapsed_before = state["epoch"] + 1, state["training_wall_seconds"]
        generator.set_state(state["loader_rng"].cpu())
        restore_rng(state["rng"])
        if start_epoch >= config["epochs"] or bad_epochs >= config["patience"]:
            summary_path = run_dir / "training-summary.json"
            if summary_path.exists():
                previous_summary = json.loads(summary_path.read_text())
                if previous_summary["status"] == "completed":
                    return previous_summary
    else:
        (run_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
        write_json(run_dir / "metadata.json", {
            "split_sha256": split_hash, "source_sha256": capture_sources(run_dir),
            "environment": json.loads(Path("experiments/environment.json").read_text()),
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "labeled_images": len(labeled), "validation_images": len(validation),
            "unlabeled_pool_images": len(unlabeled) if teacher else 0,
            "teacher_parameters": sum(p.numel() for p in teacher.model.parameters()) if teacher else 0,
            "git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None,
            "development_smoke": config.get("development_smoke", False)})
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    writer = SummaryWriter(str(run_dir / "tensorboard"), purge_step=start_epoch+1 if resume else None)
    try:
        for epoch in range(start_epoch, config["epochs"]):
            if bad_epochs >= config["patience"]:
                break
            epoch_start = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            model.train()
            labeled_order = hashlib.sha256()
            total_loss, total_supervised, samples, steps = 0.0, 0.0, 0, 0
            pseudo_totals = {"mean_confidence": 0.0, "coverage": 0.0, "effective_weight": 0.0, "loss": 0.0}
            unlabeled_samples = 0
            warmup = config.get("warmup_epochs", 1)
            use_unlabeled = teacher is not None and epoch >= warmup
            unsup_weight = config.get("unsupervised_weight", 1.0) * min(1.0, (epoch-warmup+1)/max(1, config.get("ramp_epochs", 5))) if use_unlabeled else 0.0
            unlabeled_iterator = iter(unlabeled_loader) if use_unlabeled else None
            lr = optimizer.param_groups[0]["lr"]
            for index, batch in enumerate(train_loader):
                if config.get("max_train_batches") is not None and index >= config["max_train_batches"]:
                    break
                images = batch["image"].to(device, non_blocking=True)
                labeled_order.update(("\n".join(batch["id"])+"\n").encode())
                masks = batch["mask"].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=config["amp"] and device.type == "cuda"):
                    labeled_loss = supervised_loss(model(images), masks, config["dice_weight"], config["boundary_weight"])
                    loss = labeled_loss
                    if use_unlabeled:
                        try:
                            unlabeled_batch = next(unlabeled_iterator)
                        except StopIteration:
                            unlabeled_iterator = iter(unlabeled_loader)
                            unlabeled_batch = next(unlabeled_iterator)
                        # The image-only loader cannot supply ground-truth masks.
                        if "mask" in unlabeled_batch:
                            raise RuntimeError("Unlabeled annotation leakage")
                        weak = unlabeled_batch["weak"].to(device, non_blocking=True)
                        strong = unlabeled_batch["strong"].to(device, non_blocking=True)
                        with torch.no_grad():
                            teacher_logits = teacher.model(weak)
                        unsupervised_loss, pseudo_stats = pseudo_label_loss(model(strong), teacher_logits, config["method"],
                            config.get("confidence_threshold", 0.8), config.get("confidence_gamma", 2.0))
                        loss = loss + unsup_weight * unsupervised_loss
                        size = len(weak)
                        unlabeled_samples += size
                        for key, value in pseudo_stats.items():
                            pseudo_totals[key] += value * size
                        pseudo_totals["loss"] += float(unsupervised_loss.detach()) * size
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"], error_if_nonfinite=True)
                optimizer.step()
                if teacher:
                    teacher.update(model)
                total_loss += float(loss.detach()) * len(images)
                total_supervised += float(labeled_loss.detach()) * len(images)
                samples += len(images)
                steps += 1
            if not steps:
                raise ValueError("No training batches")
            if device.type == "cuda":
                torch.cuda.synchronize()
            training_seconds = time.perf_counter() - epoch_start
            # Shut down this epoch's partially consumed unlabeled worker iterator before validation.
            del unlabeled_iterator
            result = evaluate(model, val_loader, device, config["amp"], config.get("max_val_batches"),
                              loss_kwargs={"dice_weight": config["dice_weight"], "boundary_weight": config["boundary_weight"]})
            improved = result["miou"] > best
            best, bad_epochs = (result["miou"], 0) if improved else (best, bad_epochs + 1)
            scheduler.step()
            row = {"epoch": epoch + 1, "train_loss": total_loss/samples, "learning_rate": lr,
                   "supervised_loss": total_supervised/samples,
                   "labeled_order_sha256": labeled_order.hexdigest(),
                   "training_seconds": training_seconds,
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
                   "peak_reserved_bytes": torch.cuda.max_memory_reserved() if device.type == "cuda" else 0,
                   "train_images": samples, "optimizer_steps": steps, "last_gradient_norm": float(norm),
                   "epoch_seconds": time.perf_counter()-epoch_start, "validation": result}
            if teacher:
                row["pseudo_labels"] = {key: value/unlabeled_samples if unlabeled_samples else None for key, value in pseudo_totals.items()}
                row["pseudo_labels"].update({"unlabeled_images": unlabeled_samples, "unsupervised_weight": unsup_weight})
            row["compute"] = {"student_labeled_forward_batches": steps, "student_strong_forward_batches": steps if use_unlabeled else 0,
                              "teacher_weak_forward_batches": steps if use_unlabeled else 0,
                              "teacher_ema_updates": steps if teacher else 0, "labeled_images": samples,
                              "unlabeled_images": unlabeled_samples}
            history.append(row)
            elapsed = elapsed_before + time.perf_counter()-started
            state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
                     "config": config, "split_sha256": split_hash, "history": history,
                     "best": best, "bad_epochs": bad_epochs, "rng": rng_state(),
                     "loader_rng": generator.get_state(), "training_wall_seconds": elapsed}
            if teacher:
                state.update({"teacher": teacher.model.state_dict(), "unlabeled_loader_rng": unlabeled_generator.get_state()})
            save_checkpoint(checkpoint_dir / "last.pt", state)
            if improved:
                save_checkpoint(checkpoint_dir / "best.pt", state)
                write_json(run_dir / "best-validation.json", {"epoch": epoch+1, **result})
            if epoch+1 in config.get("checkpoint_epochs", []):
                save_checkpoint(checkpoint_dir / f"epoch_{epoch+1:03d}.pt", state)
            write_json(run_dir / "history.json", history)
            writer.add_scalar("loss/train", row["train_loss"], epoch+1)
            writer.add_scalar("loss/validation", result["loss"], epoch+1)
            writer.add_scalar("loss/supervised", row["supervised_loss"], epoch+1)
            writer.add_scalar("metrics/validation_miou", result["miou"], epoch+1)
            writer.add_scalar("metrics/validation_dice", result["dice"], epoch+1)
            if teacher and unlabeled_samples:
                writer.add_scalar("pseudo/coverage", row["pseudo_labels"]["coverage"], epoch+1)
                writer.add_scalar("pseudo/confidence", row["pseudo_labels"]["mean_confidence"], epoch+1)
            writer.flush()
            print(f"Epoch {epoch+1}/{config['epochs']} loss={row['train_loss']:.4f} val_mIoU={result['miou']:.4f} val_Dice={result['dice']:.4f} seconds={row['epoch_seconds']:.1f}", flush=True)
            if stop_after is not None and len(history) >= stop_after:
                break
    finally:
        writer.close()
    complete = len(history) >= config["epochs"] or bad_epochs >= config["patience"]
    summary = {"status": "completed" if complete else "interrupted_at_epoch_boundary",
               "epochs_completed": len(history), "best_validation_miou": best,
               "training_wall_seconds": elapsed_before + time.perf_counter()-started,
               "optimizer_steps": sum(row["optimizer_steps"] for row in history),
               "peak_allocated_bytes_this_session": max((r.get("peak_allocated_bytes", 0) for r in history[start_epoch:]), default=0),
               "peak_reserved_bytes_this_session": max((r.get("peak_reserved_bytes", 0) for r in history[start_epoch:]), default=0),
               "peak_allocated_bytes_all_epochs": max((r.get("peak_allocated_bytes", 0) for r in history), default=0),
               "training_only_seconds": sum(r.get("training_seconds", 0) for r in history),
               "compute_totals": {key: sum(r.get("compute", {}).get(key, 0) for r in history) for key in
                                  ("student_labeled_forward_batches", "student_strong_forward_batches", "teacher_weak_forward_batches", "teacher_ema_updates", "labeled_images", "unlabeled_images")},
               "development_smoke": config.get("development_smoke", False), "seed": config["seed"], "budget": config["budget"]}
    write_json(run_dir / "training-summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--stop-after", type=int, help="Stop at an epoch boundary to test resumption")
    args = parser.parse_args()
    print(json.dumps(train(args.config, args.resume, args.stop_after), indent=2))


if __name__ == "__main__":
    main()
