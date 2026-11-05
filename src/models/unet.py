import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock(nn.Sequential):
    def __init__(self, incoming, outgoing):
        super().__init__(nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False),
                         nn.GroupNorm(min(8, outgoing), outgoing), nn.ReLU(inplace=True),
                         nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False),
                         nn.GroupNorm(min(8, outgoing), outgoing), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, num_classes=3, base_channels=16, depth=4):
        super().__init__()
        if base_channels % 8 or depth < 1:
            raise ValueError("Use a channel width divisible by 8 and positive depth")
        channels = [base_channels * 2**i for i in range(depth + 1)]
        self.encoder = nn.ModuleList([ConvBlock(3 if i == 0 else channels[i-1], c)
                                      for i, c in enumerate(channels)])
        self.decoder = nn.ModuleList([ConvBlock(channels[i+1]+channels[i], channels[i])
                                      for i in reversed(range(depth))])
        self.head = nn.Conv2d(channels[0], num_classes, 1)

    def forward(self, x):
        features = []
        for i, block in enumerate(self.encoder):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            features.append(x)
        for block, skip in zip(self.decoder, reversed(features[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = block(torch.cat((x, skip), dim=1))
        return self.head(x)
