"""Self-contained VideoMAE V2 ViT-S/B backbone matching OpenGVLab/VideoMAEv2 checkpoints.

Supports Flash SDPA via `torch.nn.functional.scaled_dot_product_attention`, q_bias/v_bias
parameters matching official K710-distilled checkpoints, and layer-wise LR decay indexing.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rand = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x.div(keep) * rand.floor()


class PatchEmbed3D(nn.Module):
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        num_frames: int = 16,
        tubelet_size: int = 2,
    ) -> None:
        super().__init__()
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        self.tubelet_size = tubelet_size
        self.num_frames = num_frames
        self.num_patches = (img_size // patch_size) * (img_size // patch_size) * (num_frames // tubelet_size)
        self.proj = nn.Conv3d(
            in_chans,
            embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, T, H, W) -> (B, N, D)
        return self.proj(x).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.register_parameter("q_bias", None)
            self.register_parameter("v_bias", None)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, n, ch = x.shape
        qkv_bias = None
        if self.q_bias is not None and self.v_bias is not None:
            qkv_bias = torch.cat(
                (self.q_bias, torch.zeros_like(self.v_bias), self.v_bias), dim=0
            )
        qkv = F.linear(x, self.qkv.weight, qkv_bias)
        qkv = qkv.reshape(bsz, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop if self.training else 0.0
        )
        out = out.transpose(1, 2).reshape(bsz, n, ch)
        return self.proj_drop(self.proj(out))


class Mlp(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0, drop: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, mlp_ratio=mlp_ratio, drop=drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


def _sinusoid_encoding_table(n_position: int, d_hid: int) -> torch.Tensor:
    positions = torch.arange(n_position, dtype=torch.float32).unsqueeze(1)
    div = torch.pow(10000.0, 2.0 * (torch.arange(d_hid, dtype=torch.float32) // 2) / d_hid)
    table = positions / div
    table[:, 0::2] = torch.sin(table[:, 0::2])
    table[:, 1::2] = torch.cos(table[:, 1::2])
    return table.unsqueeze(0)


class VideoMAEv2Classifier(nn.Module):
    """VideoMAE V2 ViT backbone with mean pooling + LayerNorm + linear head."""

    def __init__(
        self,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        num_classes: int = 2,
        img_size: int = 224,
        patch_size: int = 16,
        num_frames: int = 16,
        tubelet_size: int = 2,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_layers = depth
        self.patch_embed = PatchEmbed3D(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            num_frames=num_frames,
            tubelet_size=tubelet_size,
        )
        self.register_buffer(
            "pos_embed",
            _sinusoid_encoding_table(self.patch_embed.num_patches, embed_dim),
            persistent=True,
        )
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=4.0,
                    qkv_bias=True,
                    drop_path=dpr[i],
                )
                for i in range(depth)
            ]
        )
        self.fc_norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head = nn.Linear(embed_dim, num_classes)

    def get_layer_id(self, param_name: str) -> int:
        if param_name.startswith(("patch_embed", "pos_embed")):
            return 0
        if param_name.startswith("blocks."):
            return int(param_name.split(".")[1]) + 1
        return self.num_layers + 1

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        if x.size(1) == self.pos_embed.size(1):
            x = x + self.pos_embed.to(dtype=x.dtype, device=x.device)
        else:
            # Interpolate position embedding if resolution/frames differ from default.
            n_pos = self.pos_embed.size(1)
            pe = self.pos_embed[:, : n_pos].to(dtype=x.dtype, device=x.device)
            if pe.size(1) == x.size(1):
                x = x + pe
            else:
                x = x + F.interpolate(
                    pe.transpose(1, 2), size=x.size(1), mode="linear", align_corners=False
                ).transpose(1, 2)
        for blk in self.blocks:
            x = blk(x)
        return self.fc_norm(x.mean(dim=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(x))


def build_videomae_v2(
    cfg: dict[str, Any], pretrained: bool = True, num_classes: int = 2, input_size: int | None = None
) -> VideoMAEv2Classifier:
    is_small = "s" == cfg["name"].rsplit("_", 1)[-1]
    embed_dim = 384 if is_small else 768
    num_heads = 6 if is_small else 12
    size = int(input_size or cfg.get("input_size", 224))

    model = VideoMAEv2Classifier(
        embed_dim=embed_dim,
        depth=12,
        num_heads=num_heads,
        num_classes=num_classes,
        img_size=size,
        patch_size=int(cfg.get("patch_size", 16)),
        num_frames=int(cfg.get("num_frames", 16)),
        tubelet_size=int(cfg.get("tubelet_size", 2)),
        drop_path_rate=float(cfg.get("drop_path", 0.1)),
    )
    if pretrained:
        from huggingface_hub import hf_hub_download

        loader = cfg["loader"]
        ckpt_path = hf_hub_download(repo_id=loader["repo_id"], filename=loader["filename"])
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        for key in ("module", "model", "state_dict"):
            if isinstance(raw, dict) and key in raw and isinstance(raw[key], dict):
                raw = raw[key]
                break
        state = {}
        for k, v in raw.items():
            clean = k.removeprefix("module.")
            if clean.startswith("head."):
                continue
            state[clean] = v
        missing, unexpected = model.load_state_dict(state, strict=False)
        missing_backbone = [k for k in missing if not k.startswith(("head.", "pos_embed"))]
        if missing_backbone:
            raise RuntimeError(
                f"VideoMAE V2 ({cfg['name']}) missing backbone keys: {missing_backbone[:10]} "
                f"(unexpected: {unexpected[:10]})"
            )
    return model
