"""A self-contained attention multiple-instance-learning aggregator.

Once every tile of a slide is a feature vector, the slide is just a *bag*: a
``[n_tiles, dim]`` tensor with a single slide-level label and no per-tile labels.
Multiple-instance learning is how you train on that weak signal.

The aggregator here is gated-attention MIL (Ilse et al., 2018). It projects each
tile feature, scores it with a gated-attention branch, turns those scores into
weights that sum to one over the tiles, and pools the tiles into a single slide
vector that a linear head classifies. The attention weights are the interpretable
by-product: painting them back onto the slide shows which tiles drove the call.

It is tiny (a couple of million parameters at full width, far fewer when narrow)
and trains in minutes on CPU because it only ever sees the cached feature vectors,
never an image.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class AttentionMIL(nn.Module):
    """Gated-attention MIL over a bag of tile features.

    Args:
        feature_dim: width of each incoming tile feature (1536 for H-optimus-0).
        hidden_dim: width of the per-tile projection.
        attention_dim: width of the two gated-attention branches.
        num_classes: output classes (2 for tumor vs. normal).
        dropout: dropout applied after the tile projection.
    """

    def __init__(
        self,
        feature_dim: int = 1536,
        hidden_dim: int = 256,
        attention_dim: int = 128,
        num_classes: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.project = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        # Gated attention: one tanh branch, one sigmoid gate, combined per tile.
        self.attention_v = nn.Linear(hidden_dim, attention_dim)
        self.attention_u = nn.Linear(hidden_dim, attention_dim)
        self.attention_w = nn.Linear(attention_dim, 1)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, bag: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Aggregate a bag of tiles into a slide prediction.

        Args:
            bag: tile features of shape ``[n_tiles, feature_dim]``.

        Returns:
            logits: slide-level logits of shape ``[1, num_classes]``.
            attention: per-tile weights of shape ``[n_tiles]`` that sum to 1.
        """
        if bag.dim() != 2:
            raise ValueError(f"expected a [n_tiles, feature_dim] bag, got {tuple(bag.shape)}")

        h = self.project(bag)                                    # [n, hidden]
        gate = torch.tanh(self.attention_v(h)) * torch.sigmoid(self.attention_u(h))
        scores = self.attention_w(gate)                          # [n, 1]
        attention = torch.softmax(scores, dim=0)                 # [n, 1], sums to 1
        slide_vector = (attention * h).sum(dim=0, keepdim=True)  # [1, hidden]
        logits = self.head(slide_vector)                         # [1, num_classes]
        return logits, attention.squeeze(-1)


def build_mil(
    feature_dim: int = 1536,
    hidden_dim: int = 256,
    attention_dim: int = 128,
    dropout: float = 0.25,
) -> AttentionMIL:
    """Full-size aggregator for training on cached features."""
    return AttentionMIL(
        feature_dim=feature_dim,
        hidden_dim=hidden_dim,
        attention_dim=attention_dim,
        dropout=dropout,
    )


def build_tiny_mil(feature_dim: int = 32) -> AttentionMIL:
    """A minimal aggregator that builds instantly on CPU. Used by the tests."""
    return AttentionMIL(
        feature_dim=feature_dim,
        hidden_dim=16,
        attention_dim=8,
        dropout=0.0,
    )


def slide_probability(logits: torch.Tensor) -> float:
    """Positive-class (tumor) probability from a ``[1, 2]`` logit tensor."""
    return float(torch.softmax(logits, dim=-1)[0, 1])
