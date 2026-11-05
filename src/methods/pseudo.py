"""Dense pseudo-label variants inspired by Mean Teacher and FixMatch."""
import copy

import torch
from torch.nn import functional as F


class EMATeacher:
    def __init__(self, student, decay=0.99):
        if not 0 <= decay < 1:
            raise ValueError("EMA decay must be in [0, 1)")
        self.model = copy.deepcopy(student).eval().requires_grad_(False)
        self.decay = decay

    @torch.no_grad()
    def update(self, student):
        for teacher, source in zip(self.model.parameters(), student.parameters(), strict=True):
            teacher.mul_(self.decay).add_(source.detach(), alpha=1-self.decay)
        for teacher, source in zip(self.model.buffers(), student.buffers(), strict=True):
            teacher.copy_(source)
        self.model.eval()


def pseudo_label_loss(student_logits, teacher_logits, method, threshold=0.8, gamma=2.0):
    if method not in ("naive", "threshold", "confidence"):
        raise ValueError(f"Unknown semi-supervised method: {method}")
    if not 0 <= threshold <= 1 or gamma < 0:
        raise ValueError("Threshold must be in [0,1] and gamma nonnegative")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError("Weak/strong predictions must be spatially aligned")
    confidence, pseudo = teacher_logits.detach().float().softmax(1).max(1)
    selected = torch.ones_like(confidence, dtype=torch.bool) if method == "naive" else confidence >= threshold
    weight = selected.float()
    if method == "confidence":
        weight = weight * confidence.pow(gamma)
    per_pixel = F.cross_entropy(student_logits.float(), pseudo, reduction="none")
    # All-pixel normalization preserves coverage as a real part of the objective.
    loss = (per_pixel * weight).mean()
    stats = {"mean_confidence": float(confidence.mean()), "coverage": float(selected.float().mean()),
             "effective_weight": float(weight.mean())}
    return loss, stats
