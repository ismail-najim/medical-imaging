"""Vision backbone (via timm) + two classification heads + a calibration buffer.

Default backbone is a DINOv2 ViT-L (Apache-2.0). `backbone_name`/`pretrained`
overrides let tests build a TINY random-init model offline — e.g.
`vit_tiny_patch16_224`, `pretrained=False` — that needs no network and no weights.
"""
import timm
import torch
import torch.nn as nn


class LesionTriage(nn.Module):
    """DINOv2 (or any timm) backbone with a malignant-triage head and a 7-way head.

    - `head_bin`: Linear(d, 1) -> malignant logit. This is the triage signal.
    - `head7` : Linear(d, 7) -> lesion class, an auxiliary / interpretability head.

    Modes:
      - "linear_probe": freeze the backbone, train the heads only.
      - "lora"        : freeze the backbone, inject LoRA adapters on the attention
                        qkv projections, train adapters + heads.
      - "full"        : fine-tune everything.
    """

    def __init__(self, backbone="vit_large_patch14_dinov2.lvd142m", n7=7,
                 mode="linear_probe", lora_r=16, backbone_name=None, pretrained=True):
        super().__init__()
        name = backbone_name if backbone_name is not None else backbone
        self.bb = timm.create_model(name, pretrained=pretrained, num_classes=0)
        d = self.bb.num_features
        if mode in ("linear_probe", "lora"):
            for p in self.bb.parameters():
                p.requires_grad = False
        if mode == "lora":
            from peft import LoraConfig, get_peft_model
            self.bb = get_peft_model(self.bb, LoraConfig(
                r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05, bias="none",
                target_modules=["qkv"]))
        self.head_bin = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.2), nn.Linear(d, 1))
        self.head7 = nn.Sequential(nn.LayerNorm(d), nn.Dropout(0.2), nn.Linear(d, n7))
        self.register_buffer("temperature", torch.ones(1))   # set by calibration
        self.n7 = n7

    def forward(self, x):
        f = self.bb(x)
        return self.head_bin(f).squeeze(-1), self.head7(f)

    def predict_proba(self, x):
        """Temperature-scaled malignant probability (the calibrated triage number)."""
        logit, _ = self.forward(x)
        return torch.sigmoid(logit / self.temperature.clamp_min(1e-3))
