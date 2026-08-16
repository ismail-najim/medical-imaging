"""A frozen tile encoder that turns a small patch of tissue into one feature vector.

A whole-slide image is far too large to feed to a network whole (a single slide
runs to tens of billions of pixels). The standard answer is to cut the tissue
into thousands of small tiles and turn each tile into a fixed-length vector with
a pretrained pathology encoder that is never fine-tuned. Those vectors are cached
once and reused for every downstream experiment.

Encoder choices, and why license is the deciding factor:

* **H-optimus-0** (``hf-hub:bioptimus/H-optimus-0``) is a ViT-G/14 released under
  **Apache-2.0**. It is the commercial-clean default: you may redistribute and
  modify it and ship it in a product. This is the recommended backbone.
* **UNI2-h** (``hf-hub:MahmoodLab/UNI2-h``) is a strong ViT-H/14 but is released
  under a **research-only** license (no commercial use, no redistribution of
  modified weights). Use it for benchmarking comparisons only, never in anything
  that ships.

Both emit a 1536-dimensional vector per tile. ``timm`` (which fetches the weights)
is imported lazily, and a random-init tiny encoder is provided so the tests and a
first dry run need no downloads at all.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

# Normalization statistics published on the H-optimus-0 model card. The real
# encoder path uses these; the tiny random encoder ignores them.
HOPTIMUS_MEAN = (0.707223, 0.578729, 0.703617)
HOPTIMUS_STD = (0.211883, 0.230117, 0.177517)


class TinyEncoder(nn.Module):
    """A minimal random-init encoder that maps a tile to a feature vector.

    Not a pathology model — just a small convolutional stack that produces an
    output of the right shape so the pipeline (embed a tile, aggregate a bag,
    predict a slide) can be exercised on CPU with no downloads. Real runs use a
    pretrained backbone through :func:`build_encoder`.
    """

    def __init__(self, feature_dim: int = 1536) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(32, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x).flatten(1)
        return self.proj(h)


class FrozenEncoder(nn.Module):
    """Wraps a tile encoder, keeps it in eval mode, and blocks its gradients.

    The encoder is never trained. Every parameter has ``requires_grad = False``
    and the module stays in eval mode, so a forward pass is a pure, cached
    feature extraction step.
    """

    def __init__(self, backbone: nn.Module, feature_dim: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.feature_dim = feature_dim
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True) -> "FrozenEncoder":
        # Stay frozen regardless of the surrounding module's train/eval state.
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def forward(self, tiles: torch.Tensor) -> torch.Tensor:
        """Embed a batch of tiles ``[n, 3, H, W]`` into features ``[n, feature_dim]``."""
        return self.backbone(tiles).float()


def build_encoder(
    backbone_name: Optional[str] = None,
    pretrained: bool = True,
    feature_dim: int = 1536,
    device: str = "cpu",
) -> FrozenEncoder:
    """Build a frozen tile encoder.

    Args:
        backbone_name: a ``timm`` model name, e.g.
            ``"hf-hub:bioptimus/H-optimus-0"`` (Apache-2.0, the commercial-clean
            default). Pass ``None`` to build the random-init :class:`TinyEncoder`,
            which downloads nothing — this is what the tests use.
        pretrained: whether to fetch published weights for the named backbone.
            Ignored for the tiny encoder.
        feature_dim: expected output width (1536 for H-optimus-0 and UNI2-h).
        device: where to place the encoder.

    Returns:
        A :class:`FrozenEncoder` in eval mode with gradients disabled.
    """
    if backbone_name is None:
        backbone = TinyEncoder(feature_dim=feature_dim)
    else:
        backbone = _build_timm_backbone(backbone_name, pretrained)
    return FrozenEncoder(backbone, feature_dim=feature_dim).to(device)


def _build_timm_backbone(backbone_name: str, pretrained: bool) -> nn.Module:
    """Create a timm backbone that returns a pooled feature vector per image."""
    try:
        import timm
    except ImportError as exc:  # pragma: no cover - exercised only without timm
        raise ImportError(
            "Loading a pretrained tile encoder needs 'timm'. Install it with "
            "`pip install timm`, or pass backbone_name=None for the random-init "
            "encoder used by the tests."
        ) from exc

    # num_classes=0 asks timm for the pooled embedding rather than logits.
    return timm.create_model(
        backbone_name,
        pretrained=pretrained,
        num_classes=0,
        init_values=1e-5,
        dynamic_img_size=True,
    )


def build_tile_transform(tile_size: int = 224):
    """Return the preprocessing a real tile goes through before the encoder.

    Resize/center-crop to the encoder's expected input, then normalize with the
    H-optimus-0 statistics. Uses torchvision, imported lazily so the tiny-encoder
    and cached-feature paths never require it.
    """
    from torchvision import transforms

    return transforms.Compose(
        [
            transforms.Resize(tile_size),
            transforms.CenterCrop(tile_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=HOPTIMUS_MEAN, std=HOPTIMUS_STD),
        ]
    )
