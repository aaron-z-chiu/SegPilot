import math

import pytest
import torch
from torch import nn

from src.methods.pseudo import EMATeacher, pseudo_label_loss


@pytest.mark.parametrize("method", ["naive", "threshold", "confidence"])
def test_pseudo_objective_matches_formula_and_detaches_teacher(method):
    student = torch.zeros(1, 3, 1, 2, requires_grad=True)
    teacher = torch.tensor([[[[4.0, 0.0]], [[0.0, 0.0]], [[0.0, 0.0]]]], requires_grad=True)
    confidence = teacher.detach().softmax(1).max(1).values
    weight = torch.ones_like(confidence) if method == "naive" else (confidence >= 0.8).float()
    if method == "confidence":
        weight *= confidence.square()
    loss, stats = pseudo_label_loss(student, teacher, method, threshold=0.8, gamma=2)
    assert float(loss.detach()) == pytest.approx(math.log(3) * float(weight.mean()))
    assert stats["coverage"] == (1.0 if method == "naive" else 0.5)
    loss.backward()
    assert teacher.grad is None
    assert student.grad is not None and torch.isfinite(student.grad).all()


def test_no_selected_pixels_is_zero_with_zero_finite_gradient():
    student = torch.randn(2, 3, 8, 8, requires_grad=True)
    teacher = torch.zeros_like(student)
    loss, stats = pseudo_label_loss(student, teacher, "confidence", threshold=1.0)
    assert float(loss.detach()) == 0 and stats["coverage"] == 0
    loss.backward()
    assert torch.equal(student.grad, torch.zeros_like(student))


def test_ema_update_frozen_teacher_and_buffer_copy():
    student = nn.Sequential(nn.Linear(2, 2, bias=False), nn.BatchNorm1d(2))
    with torch.no_grad():
        student[0].weight.fill_(1)
    teacher = EMATeacher(student, decay=0.75)
    with torch.no_grad():
        student[0].weight.fill_(3)
        student[1].running_mean.fill_(2)
    teacher.update(student)
    assert torch.equal(teacher.model[0].weight, torch.full((2, 2), 1.5))
    assert torch.equal(teacher.model[1].running_mean, torch.full((2,), 2.0))
    assert not teacher.model.training
    assert all(not p.requires_grad and p.grad is None for p in teacher.model.parameters())


def test_reject_misaligned_pseudo_predictions():
    with pytest.raises(ValueError, match="aligned"):
        pseudo_label_loss(torch.zeros(1, 3, 8, 8), torch.zeros(1, 3, 9, 9), "naive")
