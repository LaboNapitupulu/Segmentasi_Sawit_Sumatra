"""U-Net and fixed-weight seed ensemble."""

from __future__ import annotations

import torch
from torch import nn


class DoubleConv(nn.Sequential):
    def __init__(self, incoming, outgoing):
        super().__init__(
            nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False),
            nn.BatchNorm2d(outgoing),
            nn.ReLU(inplace=True),
            nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False),
            nn.BatchNorm2d(outgoing),
            nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    """Four-level U-Net returning one logit per pixel.

    The network is initialized with four input channels and the first convolution
    is replaced afterwards when needed. At a given seed, four- and ten-band models
    therefore share every initial weight outside that layer.
    """

    def __init__(self, in_channels=10, base=16):
        super().__init__()
        c = [base * 2**i for i in range(5)]
        self.enc = nn.ModuleList(
            [DoubleConv(4, c[0])] + [DoubleConv(c[i - 1], c[i]) for i in range(1, 5)]
        )
        self.up = nn.ModuleList(
            [nn.ConvTranspose2d(c[i], c[i - 1], 2, stride=2) for i in range(4, 0, -1)]
        )
        self.dec = nn.ModuleList([DoubleConv(c[i], c[i - 1]) for i in range(4, 0, -1)])
        self.output = nn.Conv2d(base, 1, 1)
        if in_channels != 4:
            self.enc[0][0] = nn.Conv2d(in_channels, base, 3, padding=1, bias=False)

    def forward(self, x):
        skips = []
        for level, encoder in enumerate(self.enc):
            x = encoder(x)
            if level < 4:
                skips.append(x)
                x = nn.functional.max_pool2d(x, 2)
        for up, decoder, skip in zip(self.up, self.dec, reversed(skips)):
            x = decoder(torch.cat([up(x), skip], dim=1))
        return self.output(x)[:, 0]


class Ensemble(nn.Module):
    """Mean sigmoid probability of several models that share one normalization."""

    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x):
        total = torch.zeros_like(x[:, 0])
        for model in self.models:
            total = total + model(x).sigmoid() / len(self.models)
        return total


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = UNet(checkpoint["channels"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()
