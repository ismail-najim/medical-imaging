"""A small, self-contained U-Net in plain PyTorch.

The network segments coronary calcium on a single axial CT slice: one input
channel (a windowed CT slice) in, one output channel (calcium vs background) out.

Channel width and depth are configurable through ``base_channels`` and ``depth``,
so a tiny version (a few thousand parameters) builds and runs a forward pass
instantly on CPU for the test suite, while a wider version is used for real
training.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two 3x3 convolutions, each followed by batch-norm and a ReLU."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """Encoder-decoder with skip connections that outputs 1-channel mask logits.

    Args:
        in_channels: input image channels (1 for a windowed CT slice).
        out_channels: output channels (1 for a binary calcium mask).
        base_channels: width of the first encoder stage; each stage doubles it.
        depth: number of down/up sampling stages.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1")

        widths = [base_channels * (2 ** i) for i in range(depth)]

        # Encoder path.
        self.downs = nn.ModuleList()
        prev = in_channels
        for w in widths:
            self.downs.append(DoubleConv(prev, w))
            prev = w
        self.pool = nn.MaxPool2d(2)

        # Bottleneck.
        self.bottleneck = DoubleConv(widths[-1], widths[-1] * 2)

        # Decoder path.
        self.ups = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        prev = widths[-1] * 2
        for w in reversed(widths):
            self.ups.append(nn.ConvTranspose2d(prev, w, kernel_size=2, stride=2))
            self.up_convs.append(DoubleConv(w * 2, w))
            prev = w

        self.head = nn.Conv2d(widths[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        for up, up_conv, skip in zip(self.ups, self.up_convs, reversed(skips)):
            x = up(x)
            # Handle odd input sizes where the upsampled map is off by a pixel.
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = torch.cat([skip, x], dim=1)
            x = up_conv(x)

        return self.head(x)


def build_unet(
    base_channels: int = 32,
    depth: int = 4,
    in_channels: int = 1,
    out_channels: int = 1,
) -> UNet:
    """Full-size model for training (default ~7M params)."""
    return UNet(in_channels, out_channels, base_channels, depth)


def build_tiny_unet() -> UNet:
    """A minimal model that builds instantly on CPU. Used by the tests."""
    return UNet(in_channels=1, out_channels=1, base_channels=4, depth=2)


class DiceBCELoss(nn.Module):
    """Combined soft-Dice and binary cross-entropy loss.

    Dice handles the heavy class imbalance (calcium is a tiny fraction of the
    pixels on a slice); BCE keeps the per-pixel gradients well behaved.
    """

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = logits.sigmoid()
        inter = (probs * target).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        dice = 1.0 - (2.0 * inter + self.smooth) / (union + self.smooth)
        return dice.mean() + self.bce(logits, target)
