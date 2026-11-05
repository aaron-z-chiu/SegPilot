import math

import pytest
import torch

from src.losses.segmentation import supervised_loss


def test_uncertain_band_multiplier_changes_only_its_cross_entropy_term():
    logits=torch.zeros(1,3,1,1,requires_grad=True)
    uncertain=torch.tensor([[[2]]])
    ordinary=torch.tensor([[[0]]])
    weighted=supervised_loss(logits,uncertain,dice_weight=0,boundary_weight=2)
    unweighted=supervised_loss(logits,uncertain,dice_weight=0,boundary_weight=1)
    assert float(weighted.detach()) == pytest.approx(2*math.log(3))
    assert float(unweighted.detach()) == pytest.approx(math.log(3))
    assert float(supervised_loss(logits,ordinary,dice_weight=0,boundary_weight=2).detach()) == pytest.approx(math.log(3))
    weighted.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0,2,0,0].item() == pytest.approx(-4/3)
