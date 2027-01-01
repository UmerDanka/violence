"""InternVideo-Next-B adapter (OpenGVLab EPD diffusion foundation model).

When external `flash_attn` wheels are unavailable (e.g., Windows or torch 2.9 ABI),
stubs the unused static imports so HuggingFace's remote-code loader succeeds, disables
the fused `flash_attn` flags so pure-PyTorch `RMSNorm`/`Mlp`/`Attention` match the
pretrained checkpoint names, and replaces `_naive_attn` with PyTorch native SDPA.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import sys
import types
from typing import Any

import torch
import torch.nn.functional as F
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


def _ensure_flash_attn_stub() -> None:
    """Register minimal placeholder modules so transformers check_imports passes."""
    def _dummy(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("flash_attn stub called; use_flash_attn must be False.")

    class _DummyModule(nn.Module):
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            super().__init__()
            raise RuntimeError("flash_attn stub instantiated; fused flags must be False.")

    def _make(name: str, attrs: dict[str, Any] | None = None) -> types.ModuleType:
        mod = sys.modules.get(name)
        if mod is None:
            mod = types.ModuleType(name)
            mod.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
            sys.modules[name] = mod
        if attrs:
            for k, v in attrs.items():
                setattr(mod, k, v)
        return mod

    _make("flash_attn")
    _make("flash_attn.flash_attn_interface", {"flash_attn_varlen_qkvpacked_func": _dummy})
    _make("flash_attn.bert_padding", {"unpad_input": _dummy, "pad_input": _dummy})
    _make("flash_attn.modules")
    _make("flash_attn.modules.mlp", {"FusedMLP": _DummyModule})
    _make("flash_attn.ops")
    _make("flash_attn.ops.rms_norm", {"DropoutAddRMSNorm": _DummyModule})


def _patch_attention_to_sdpa(backbone: nn.Module) -> None:
    """Replace O(N^2) _naive_attn with PyTorch native FlashAttention-2 SDPA."""
    patched = 0
    for mod in backbone.modules():
        if hasattr(mod, "_naive_attn") and hasattr(mod, "qkv") and hasattr(mod, "proj"):
            def _sdpa_attn(x: torch.Tensor, m: nn.Module = mod) -> torch.Tensor:
                bsz, seqlen, dim = x.shape
                qkv = (
                    m.qkv(x)
                    .reshape(bsz, seqlen, 3, m.num_heads, dim // m.num_heads)
                    .permute(2, 0, 3, 1, 4)
                )
                q, k, v = qkv.unbind(0)
                if getattr(m, "qk_normalization", False):
                    b_, h_, n_, d_ = q.shape
                    q = m.q_norm(q.transpose(1, 2).flatten(-2, -1)).view(b_, n_, h_, d_).transpose(1, 2)
                    k = m.k_norm(k.transpose(1, 2).flatten(-2, -1)).view(b_, n_, h_, d_).transpose(1, 2)
                dp = float(getattr(m.attn_drop, "p", 0.0)) if m.training else 0.0
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=dp, scale=m.scale)
                out = out.transpose(1, 2).reshape(bsz, seqlen, dim)
                out = m.proj(out)
                return m.proj_drop(out)

            mod._naive_attn = _sdpa_attn
            patched += 1
    if patched == 0:
        raise RuntimeError("No Attention modules found to patch to SDPA in InternVideo-Next.")


def build_internvideo_next(
    cfg: dict[str, Any], pretrained: bool = True, num_classes: int = 2
) -> InternVideoNextClassifier:
    use_sdpa_fallback = importlib.util.find_spec("flash_attn") is None
    if use_sdpa_fallback:
        _ensure_flash_attn_stub()

    from transformers import AutoConfig, AutoModel

    repo_id = cfg["loader"]["repo_id"]
    config = AutoConfig.from_pretrained(repo_id, trust_remote_code=True)
    if use_sdpa_fallback and isinstance(getattr(config, "model_config", None), dict):
        config.model_config["use_flash_attn"] = False
        config.model_config["use_fused_rmsnorm"] = False
        config.model_config["use_fused_mlp"] = False

    if pretrained:
        backbone = AutoModel.from_pretrained(repo_id, config=config, trust_remote_code=True)
    else:
        backbone = AutoModel.from_config(config, trust_remote_code=True)

    # config.json specifies torch_dtype="float16"; cast master weights to float32 so
    # AdamW (eps=1e-8) under BF16 autocast never overflows/NaNs after optimizer.step().
    backbone = backbone.float()

    if use_sdpa_fallback:
        _patch_attention_to_sdpa(backbone)

    embed_dim = int(getattr(config, "embed_dim", getattr(config, "hidden_size", 768)))
    return InternVideoNextClassifier(backbone, embed_dim=embed_dim, num_classes=num_classes)
