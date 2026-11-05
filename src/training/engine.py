import time

import torch
from torch.utils.data import DataLoader

from src.evaluation.metrics import SegmentationMetrics
from src.losses.segmentation import supervised_loss
from src.utils.runtime import seed_worker


def make_loader(dataset, config, shuffle=False, generator=None):
    return DataLoader(dataset, batch_size=config["batch_size"], shuffle=shuffle,
                      num_workers=config["num_workers"], pin_memory=config["device"] == "cuda",
                      worker_init_fn=seed_worker, generator=generator,
                      **({"multiprocessing_context": "spawn"} if config["num_workers"] else {}))


@torch.inference_mode()
def evaluate(model, loader, device, amp=True, max_batches=None, loss_kwargs=None):
    model.eval()
    metrics = SegmentationMetrics()
    start = time.perf_counter()
    count, loss_sum = 0, 0.0
    loss_kwargs = loss_kwargs or {"dice_weight": 0.5, "boundary_weight": 1.0}
    for index, batch in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        images = batch["image"].to(device, non_blocking=True)
        target = batch["mask"].to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            logits = model(images)
            loss = supervised_loss(logits, target, **loss_kwargs)
            prediction = logits.argmax(1)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite validation loss")
        loss_sum += float(loss) * len(images)
        metrics.update(prediction.cpu().numpy(), batch["mask"].numpy())
        count += len(images)
    if count == 0:
        raise ValueError("Evaluation dataset is empty")
    if device.type == "cuda":
        torch.cuda.synchronize()
    result = metrics.compute()
    result.update({"images": count, "loss": loss_sum/count,
                   "loss_objective": {"name": "CE + weighted macro soft Dice loss", **loss_kwargs,
                                      "aggregation": "image-weighted mean of batch objectives", "batch_size": loader.batch_size},
                   "inference_wall_seconds": time.perf_counter() - start})
    return result
