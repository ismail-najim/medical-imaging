"""A small two-headed echo network in plain PyTorch.

One shared encoder feeds two heads:

* a U-Net-style decoder that segments the left-ventricle (LV) cavity, and
* a small regression head that estimates ejection fraction (EF) from the same
  frame.

Channel width and depth are arguments, so a tiny version (a few thousand
parameters) builds and runs a forward pass instantly on CPU for the test suite,
while a wider version is used for real training.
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


class EchoNet(nn.Module):
    """Shared encoder with an LV-segmentation head and an EF-regression head.

    The encoder downsamples the frame through ``DoubleConv`` blocks to a
    bottleneck. From the bottleneck, one path decodes back to full resolution to
    produce the LV mask, and a second path global-average-pools and runs a small
    MLP to produce a single EF value.

    Args:
        in_channels: input channels (1 for a grayscale echo frame).
        seg_channels: output channels of the mask head (1 for a binary LV mask).
        base_channels: width of the first encoder stage; each stage doubles it.
        depth: number of down/up sampling stages.
        ef_hidden: hidden width of the EF regression MLP.
    """

    def __init__(
        self,
        in_channels: int = 1,
        seg_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
        ef_hidden: int = 128,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1")

        widths = [base_channels * (2 ** i) for i in range(depth)]
        bottleneck_width = widths[-1] * 2

        # Encoder path.
        self.downs = nn.ModuleList()
        prev = in_channels
        for w in widths:
            self.downs.append(DoubleConv(prev, w))
            prev = w
        self.pool = nn.MaxPool2d(2)

        # Bottleneck (shared by both heads).
        self.bottleneck = DoubleConv(widths[-1], bottleneck_width)

        # Segmentation decoder.
        self.ups = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        prev = bottleneck_width
        for w in reversed(widths):
            self.ups.append(nn.ConvTranspose2d(prev, w, kernel_size=2, stride=2))
            self.up_convs.append(DoubleConv(w * 2, w))
            prev = w
        self.seg_head = nn.Conv2d(widths[0], seg_channels, kernel_size=1)

        # EF regression head off the bottleneck.
        self.ef_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(bottleneck_width, ef_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(ef_hidden, 1),
        )

    def forward(self, x: torch.Tensor):
        """Return ``(mask_logits, ef)``.

        ``mask_logits`` has shape ``[B, seg_channels, H, W]``; ``ef`` has shape
        ``[B, 1]`` and is squashed to ``[0, 1]`` (a fraction, so multiply by 100
        for a percentage).
        """
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)

        # EF path reads the bottleneck directly.
        ef = torch.sigmoid(self.ef_head(x))

        # Segmentation path decodes back to full resolution.
        for up, up_conv, skip in zip(self.ups, self.up_convs, reversed(skips)):
            x = up(x)
            # Handle odd input sizes where the upsampled map is off by a pixel.
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = torch.cat([skip, x], dim=1)
            x = up_conv(x)

        mask_logits = self.seg_head(x)
        return mask_logits, ef


def build_echonet(
    base_channels: int = 32,
    depth: int = 4,
    in_channels: int = 1,
    seg_channels: int = 1,
    ef_hidden: int = 128,
) -> EchoNet:
    """Full-size model for training (default ~8M params)."""
    return EchoNet(in_channels, seg_channels, base_channels, depth, ef_hidden)


def build_tiny_echonet() -> EchoNet:
    """A minimal model that builds instantly on CPU. Used by the tests."""
    return EchoNet(in_channels=1, seg_channels=1, base_channels=4, depth=2, ef_hidden=16)


class EchoLoss(nn.Module):
    """Joint loss: soft-Dice + BCE for the mask, MSE for EF.

    Dice handles the class imbalance (the LV cavity is a small fraction of the
    frame); BCE keeps the per-pixel gradients well behaved; the EF term is a
    plain squared error on the fraction in ``[0, 1]``. ``ef_weight`` balances the
    two tasks.
    """

    def __init__(self, ef_weight: float = 1.0, smooth: float = 1.0) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.mse = nn.MSELoss()
        self.ef_weight = ef_weight
        self.smooth = smooth

    def forward(
        self,
        mask_logits: torch.Tensor,
        ef_pred: torch.Tensor,
        mask_target: torch.Tensor,
        ef_target: torch.Tensor,
    ) -> torch.Tensor:
        probs = mask_logits.sigmoid()
        inter = (probs * mask_target).sum(dim=(2, 3))
        union = probs.sum(dim=(2, 3)) + mask_target.sum(dim=(2, 3))
        dice = 1.0 - (2.0 * inter + self.smooth) / (union + self.smooth)
        seg_loss = dice.mean() + self.bce(mask_logits, mask_target)
        ef_loss = self.mse(ef_pred, ef_target)
        return seg_loss + self.ef_weight * ef_loss
