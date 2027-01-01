"""VideoMamba-S adapter (OpenGVLab/VideoMamba).

Requires `mamba-ssm` + `causal-conv1d` on Linux CUDA (SACF L4/L40S).
"""

from __future__ import annotations

import platform
from typing import Any

import torch
from torch import nn


class VideoMambaClassifier(nn.Module):
    """Thin wrapper normalizing VideoMamba forward signature for Q1 training."""

    def __init__(self, backbone: nn.Module, embed_dim: int = 384, num_classes: int = 2) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone.forward_features(x)
        if feats.ndim == 3:
            feats = feats.mean(dim=1)
        return self.head(feats)


def build_videomamba(
    cfg: dict[str, Any], pretrained: bool = True, num_classes: int = 2
) -> VideoMambaClassifier:
    try:
        import mamba_ssm  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            f"VideoMamba-S requires `mamba-ssm` and `causal-conv1d` on Linux CUDA "
            f"(current platform: {platform.system()}). Run VideoMamba-S on SACF L4."
        ) from exc

    from huggingface_hub import hf_hub_download

    try:
        from videomamba import videomamba_small  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Install OpenGVLab/VideoMamba package on SACF Linux CUDA to instantiate videomamba_small."
        ) from exc

    backbone = videomamba_small(
        pretrained=False,
        num_classes=0,
        num_frames=int(cfg.get("num_frames", 16)),
        drop_path_rate=float(cfg.get("drop_path", 0.1)),
    )
    if pretrained:
        loader = cfg["loader"]
        ckpt_path = hf_hub_download(repo_id=loader["repo_id"], filename=loader["filename"])
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        for key in ("model", "module", "state_dict"):
            if isinstance(raw, dict) and key in raw and isinstance(raw[key], dict):
                raw = raw[key]
                break
        state = {
            k.removeprefix("module."): v
            for k, v in raw.items()
            if not k.removeprefix("module.").startswith("head.")
        }
        backbone.load_state_dict(state, strict=False)
    return VideoMambaClassifier(backbone, embed_dim=384, num_classes=num_classes)
