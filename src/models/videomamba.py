"""VideoMamba-S adapter (OpenGVLab/VideoMamba).

Requires `mamba-ssm` + `causal-conv1d` on Linux CUDA (SACF L4/L40S).
"""

from __future__ import annotations

import importlib.util
import inspect
import platform
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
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


def _mamba_inner_fn_no_out_proj(
    xz: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv1d_bias: torch.Tensor | None,
    x_proj_weight: torch.Tensor,
    delta_proj_weight: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor | None = None,
    C: torch.Tensor | None = None,
    D: torch.Tensor | None = None,
    delta_bias: torch.Tensor | None = None,
    B_proj_bias: torch.Tensor | None = None,
    C_proj_bias: torch.Tensor | None = None,
    delta_softplus: bool = True,
) -> torch.Tensor:
    """Exact unfused/kernel-backed match to OpenGVLab's MambaInnerFnNoOutProj.

    Uses installed `causal_conv1d_fn` and `selective_scan_fn` (mamba-ssm 2.x).
    """
    from causal_conv1d import causal_conv1d_fn  # type: ignore[import-not-found]
    from mamba_ssm.ops.selective_scan_interface import (  # type: ignore[import-not-found]
        selective_scan_fn,
    )

    if xz.stride(-1) != 1:
        xz = xz.contiguous()
    seqlen = xz.shape[-1]
    delta_rank = delta_proj_weight.shape[1]
    d_state = A.shape[-1] * (1 if not A.is_complex() else 2)

    x, z = xz.chunk(2, dim=1)
    x = x.contiguous()
    z = z.contiguous()

    target_dtype = x.dtype
    conv_w = conv1d_weight.reshape(conv1d_weight.shape[0], conv1d_weight.shape[-1]).to(
        dtype=target_dtype
    ).contiguous()
    cb = (
        conv1d_bias.to(dtype=target_dtype).contiguous()
        if conv1d_bias is not None
        else None
    )
    x_proj_w = x_proj_weight.to(dtype=target_dtype)
    delta_proj_w = delta_proj_weight.to(dtype=target_dtype)

    x_conv = causal_conv1d_fn(x, conv_w, cb, activation="silu")
    x_dbl = F.linear(x_conv.transpose(1, 2).reshape(-1, x_conv.shape[1]), x_proj_w)
    delta = (
        (delta_proj_w @ x_dbl[:, :delta_rank].t())
        .view(delta_proj_w.shape[0], x_conv.shape[0], seqlen)
        .transpose(0, 1)
        .contiguous()
    )

    if B is None:
        B_t = x_dbl[:, delta_rank : delta_rank + d_state]
        if B_proj_bias is not None:
            B_t = B_t + B_proj_bias.to(dtype=B_t.dtype)
        B = B_t.view(x_conv.shape[0], seqlen, d_state).transpose(1, 2).contiguous()
    else:
        B = B.contiguous()

    if C is None:
        C_t = x_dbl[:, -d_state:]
        if C_proj_bias is not None:
            C_t = C_t + C_proj_bias.to(dtype=C_t.dtype)
        C = C_t.view(x_conv.shape[0], seqlen, d_state).transpose(1, 2).contiguous()
    else:
        C = C.contiguous()

    return selective_scan_fn(
        x_conv,
        delta,
        A.float(),
        B,
        C,
        D.float() if D is not None else None,
        z=z,
        delta_bias=delta_bias.float() if delta_bias is not None else None,
        delta_softplus=delta_softplus,
    )


def _ensure_bimamba_shims() -> None:
    """Attach OpenGVLab's bidirectional Mamba module onto installed mamba-ssm 2.x."""
    _ensure_mamba_layernorm_shim()
    import mamba_ssm.ops.selective_scan_interface as ssi  # type: ignore[import-not-found]

    if not hasattr(ssi, "mamba_inner_fn_no_out_proj"):
        ssi.mamba_inner_fn_no_out_proj = _mamba_inner_fn_no_out_proj
    if not hasattr(ssi, "bimamba_inner_fn"):
        ssi.bimamba_inner_fn = None

    import mamba_ssm.modules  # type: ignore[import-not-found]
    import mamba_ssm.modules.mamba_simple as ms_mod  # type: ignore[import-not-found]

    if "bimamba" not in inspect.signature(ms_mod.Mamba.__init__).parameters:
        local_ms = (
            REPO_ROOT
            / "third_party"
            / "VideoMamba"
            / "mamba"
            / "mamba_ssm"
            / "modules"
            / "mamba_simple.py"
        )
        if not local_ms.exists():
            raise RuntimeError(
                f"Installed mamba_ssm.modules.mamba_simple.Mamba lacks 'bimamba' and "
                f"OpenGVLab copy was not found at {local_ms}."
            )
        spec = importlib.util.spec_from_file_location(
            "mamba_ssm.modules.mamba_simple", local_ms
        )
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load module spec from {local_ms}")
        patched = importlib.util.module_from_spec(spec)
        sys.modules["mamba_ssm.modules.mamba_simple"] = patched
        spec.loader.exec_module(patched)
        mamba_ssm.modules.mamba_simple = patched
        ms_mod = patched

    if "bimamba" not in inspect.signature(ms_mod.Mamba.__init__).parameters:
        raise RuntimeError(
            "Failed to patch mamba_ssm.modules.mamba_simple.Mamba with 'bimamba' support."
        )


def _import_videomamba_small():
    _ensure_bimamba_shims()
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

    state: dict[str, torch.Tensor] | None = None
    kernel_size = 1
    if pretrained:
        from huggingface_hub import hf_hub_download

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
        if "patch_embed.proj.weight" in state and state["patch_embed.proj.weight"].ndim == 5:
            kernel_size = int(state["patch_embed.proj.weight"].shape[2])

    videomamba_small = _import_videomamba_small()
    sig = inspect.signature(videomamba_small)
    kwargs: dict[str, Any] = {
        "pretrained": False,
        "num_classes": 0,
        "num_frames": int(cfg.get("num_frames", 16)),
        "kernel_size": kernel_size,
        "drop_path_rate": float(cfg.get("drop_path", 0.1)),
    }
    if "img_size" in sig.parameters:
        kwargs["img_size"] = int(cfg.get("input_size", 224))
    backbone = videomamba_small(**kwargs)
    if not (
        len(getattr(backbone, "layers", [])) > 0
        and hasattr(backbone.layers[0].mixer, "A_b_log")
    ):
        raise RuntimeError("VideoMamba backbone did not initialize bidirectional Mamba layers.")
    if state is not None:
        missing, unexpected = backbone.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"VideoMamba strict weight load failed: "
                f"missing={len(missing)} {missing[:8]}, unexpected={len(unexpected)} {unexpected[:8]}"
            )
    return VideoMambaClassifier(backbone, embed_dim=384, num_classes=num_classes)
