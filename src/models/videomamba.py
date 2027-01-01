"""VideoMamba-S adapter (OpenGVLab/VideoMamba).

Requires `mamba-ssm` + `causal-conv1d` on Linux CUDA (SACF L4/L40S).
"""

from __future__ import annotations

import inspect
import platform
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class VideoMambaClassifier(nn.Module):
    """Thin wrapper normalizing VideoMamba forward signature for Q1 training."""

    def __init__(self, backbone: nn.Module, embed_dim: int = 384, num_classes: int = 2) -> None:
        super().__init__()
        self.backbone = backbone
        self.num_layers = len(getattr(backbone, "layers", [])) or 24
        self.head = nn.Linear(embed_dim, num_classes)

    def get_layer_id(self, param_name: str) -> int:
        if "layers." in param_name:
            parts = param_name.split(".")
            for i, p in enumerate(parts):
                if p == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                    return int(parts[i + 1]) + 1
        if param_name.startswith(("head.", "backbone.norm_f.")):
            return self.num_layers + 1
        return 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone.forward_features(x)
        if feats.ndim == 3:
            feats = feats.mean(dim=1)
        return self.head(feats)


def _ensure_mamba_layernorm_shim() -> None:
    """Compat shim: mamba-ssm>=2.x renamed `ops.triton.layernorm` to `ops.triton.layer_norm`."""
    if "mamba_ssm.ops.triton.layernorm" in sys.modules:
        return
    try:
        import mamba_ssm.ops.triton.layernorm  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        try:
            import mamba_ssm.ops.triton.layer_norm as ln_mod  # type: ignore[import-not-found]

            sys.modules["mamba_ssm.ops.triton.layernorm"] = ln_mod
        except ImportError:
            pass


def _import_videomamba_small():
    _ensure_mamba_layernorm_shim()
    try:
        from videomamba import videomamba_small  # type: ignore[import-not-found]

        return videomamba_small
    except ImportError:
        local_models = REPO_ROOT / "third_party" / "VideoMamba" / "videomamba" / "video_sm" / "models"
        if local_models.exists():
            sys_str = str(local_models)
            if sys_str not in sys.path:
                sys.path.insert(0, sys_str)
            from videomamba import videomamba_small  # type: ignore[import-not-found]

            return videomamba_small
        raise RuntimeError(
            "Install OpenGVLab/VideoMamba (or clone into third_party/VideoMamba) "
            "on SACF Linux CUDA to instantiate videomamba_small."
        )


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

    videomamba_small = _import_videomamba_small()
    sig = inspect.signature(videomamba_small)
    kwargs: dict[str, Any] = {
        "pretrained": False,
        "num_classes": 0,
        "num_frames": int(cfg.get("num_frames", 16)),
        "drop_path_rate": float(cfg.get("drop_path", 0.1)),
    }
    if "img_size" in sig.parameters:
        kwargs["img_size"] = int(cfg.get("input_size", 224))
    backbone = videomamba_small(**kwargs)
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
