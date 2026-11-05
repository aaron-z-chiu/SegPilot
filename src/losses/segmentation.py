import torch
from torch.nn import functional as F


def supervised_loss(logits, target, dice_weight=0.5, boundary_weight=1.0):
    logits = logits.float()
    pixel_loss = F.cross_entropy(logits, target, reduction="none")
    weights = torch.where(target == 2, boundary_weight, 1.0)
    ce = (pixel_loss * weights).mean()
    prob = logits.softmax(1)
    truth = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    dice = (2 * (prob * truth).sum(dims) + 1e-6) / (prob.sum(dims) + truth.sum(dims) + 1e-6)
    return ce + dice_weight * (1 - dice.mean())
