import math

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.training.engine import evaluate


class FixedLogits(Dataset):
    def __len__(self):
        return 3

    def __getitem__(self, index):
        return {"image": torch.zeros(3, 1, 3), "mask": torch.tensor([[0, 1, 2]]), "id": str(index)}


def test_validation_loss_uses_documented_batch_objective_and_sample_weighting():
    loader = DataLoader(FixedLogits(), batch_size=2)
    result = evaluate(nn.Identity(), loader, torch.device("cpu"), amp=False)
    # Each class has n true pixels and n predicted probability mass in a batch of n images.
    def expected(n):
        soft_dice = (2*n/3 + 1e-6)/(2*n + 1e-6)
        return math.log(3) + 0.5*(1-soft_dice)
    assert result["loss"] == pytest.approx((2*expected(2)+expected(1))/3, abs=1e-6)
    assert result["images"] == 3 and result["miou"] == pytest.approx(1/9)
    assert result["loss_objective"]["aggregation"] == "image-weighted mean of batch objectives"
    assert result["loss_objective"]["batch_size"] == 2
