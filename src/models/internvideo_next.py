"""InternVideo-Next-B adapter (OpenGVLab EPD diffusion foundation model)."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class InternVideoNextClassifier(nn.Module):
    """Wraps HuggingFace InternVideo-Next backbone with LayerNorm + linear binary head."""

    def __init__(self, backbone: nn.Module, embed_dim: int = 768, num_classes: int = 2) -> None:
        super().__init__()
        self.backbone = backbone
        self.num_layers = 12
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def get_layer_id(self, param_name: str) -> int:
        if "blocks." in param_name:
            parts = param_name.split(".")
            for i, p in enumerate(parts):
                if p == "blocks" and i + 1 < len(parts) and parts[i + 1].isdigit():
                    return int(parts[i + 1]) + 1
        if param_name.startswith(("norm.", "head.")):
            return self.num_layers + 1
        return 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Expects (B, 3, T, H, W)
        if hasattr(self.backbone, "extract_features"):
            out = self.backbone.extract_features(x)
        else:
            out = self.backbone(pixel_values=x)
        if hasattr(out, "last_hidden_state"):
            feats = out.last_hidden_state
        elif isinstance(out, (tuple, list)):
            feats = out[0]
        elif isinstance(out, dict):
            feats = out.get("last_hidden_state") or next(iter(out.values()))
        else:
            feats = out
        if feats.ndim == 3:
            feats = feats.mean(dim=1)
        elif feats.ndim > 3:
            feats = feats.flatten(2).mean(dim=-1)
        return self.head(self.norm(feats))


def build_internvideo_next(
    cfg: dict[str, Any], pretrained: bool = True, num_classes: int = 2
) -> InternVideoNextClassifier:
    from transformers import AutoConfig, AutoModel

    repo_id = cfg["loader"]["repo_id"]
    config = AutoConfig.from_pretrained(repo_id, trust_remote_code=True)
    if pretrained:
        backbone = AutoModel.from_pretrained(repo_id, config=config, trust_remote_code=True)
    else:
        backbone = AutoModel.from_config(config, trust_remote_code=True)
    embed_dim = int(getattr(config, "embed_dim", getattr(config, "hidden_size", 768)))
    return InternVideoNextClassifier(backbone, embed_dim=embed_dim, num_classes=num_classes)
