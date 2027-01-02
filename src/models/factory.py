"""Config-driven model factory for Q1 deployable (<=100M) + anchor ceiling encoders."""

from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_CONFIG_DIR = REPO_ROOT / "configs" / "models"

DROPPED_MODEL_TOKENS: tuple[str, ...] = ("x3d", "mg_stf", "mgstf")


def load_model_config(name: str) -> dict[str, Any]:
    low = name.lower()
    if any(tok in low for tok in DROPPED_MODEL_TOKENS):
        raise ValueError(f"Model '{name}' is explicitly dropped from Q1 benchmark.")
    path = MODEL_CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Unknown model config: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def list_model_configs(wave: int | None = None) -> list[dict[str, Any]]:
    configs = []
    for p in sorted(MODEL_CONFIG_DIR.glob("*.yaml")):
        with p.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        if wave is None or cfg.get("wave") == wave:
            configs.append(cfg)
    return configs


def _ensure_torchvision_functional_tensor_shim() -> None:
    """Compat shim for pytorchvideo==0.1.5 with torchvision>=0.17."""
    if "torchvision.transforms.functional_tensor" in sys.modules:
        return
    try:
        import torchvision.transforms.functional_tensor  # noqa: F401
    except ModuleNotFoundError:
        import torchvision.transforms.functional as tv_f

        mod = types.ModuleType("torchvision.transforms.functional_tensor")
        mod.rgb_to_grayscale = tv_f.rgb_to_grayscale
        sys.modules["torchvision.transforms.functional_tensor"] = mod


class SlowFastWrapper(nn.Module):
    """Wraps Dual-Pathway SlowFast-R50 so it accepts a single (B, 3, 32, H, W) tensor."""

    def __init__(self, backbone: nn.Module, alpha: int = 4) -> None:
        super().__init__()
        self.backbone = backbone
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fast = x
        slow = torch.index_select(
            x,
            dim=2,
            index=torch.linspace(
                0, x.shape[2] - 1, x.shape[2] // self.alpha, device=x.device
            ).long(),
        )
        return self.backbone([slow, fast])


class VJEPA2Classifier(nn.Module):
    """V-JEPA 2.1 ViT encoder + LayerNorm + linear binary head."""

    def __init__(self, encoder: nn.Module, embed_dim: int, num_classes: int = 2) -> None:
        super().__init__()
        self.encoder = encoder
        self.num_layers = len(getattr(encoder, "blocks", [])) or 12
        self.norm = nn.LayerNorm(embed_dim, elementwise_affine=False)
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
        if x.size(2) % 2:
            x = torch.cat((x, x[:, :, -1:]), dim=2)
        tokens = self.encoder(x)
        return self.head(self.norm(tokens.mean(dim=1)))


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _build_vjepa2(
    cfg: dict[str, Any], pretrained: bool, num_classes: int
) -> nn.Module:
    loader = cfg["loader"]
    # Always load architecture with pretrained=False because upstream hub helper
    # may reference a localhost URL; fetch Meta's HTTPS checkpoint explicitly.
    # Pre-import timm/torchvision before isolating `src` so torchvision fake-op
    # registration doesn't inspect vjepa2's namespace `src` package.
    import timm  # noqa: F401

    # facebookresearch/vjepa2 uses a top-level package named `src`, which collides
    # with our repo's `src` package when invoked via `python -m src.train`.
    repo_dir = str(REPO_ROOT)
    stashed_mods = {k: v for k, v in sys.modules.items() if k == "src" or k.startswith("src.")}
    stashed_path = list(sys.path)
    for k in stashed_mods:
        del sys.modules[k]
    sys.path = [p for p in sys.path if p not in ("", repo_dir)]
    try:
        encoder, predictor = torch.hub.load(
            loader["hub_repo"],
            loader["entrypoint"],
            pretrained=False,
            trust_repo=True,
            skip_validation=True,
        )
    finally:
        for k in list(sys.modules):
            if k == "src" or k.startswith("src."):
                del sys.modules[k]
        sys.modules.update(stashed_mods)
        sys.path = stashed_path
    del predictor
    if pretrained:
        url = loader["weights_url"]
        expected_sha = loader.get("weights_sha256")
        ckpt_path = Path(torch.hub.get_dir()) / "checkpoints" / url.rsplit("/", 1)[1]
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        if not ckpt_path.exists():
            torch.hub.download_url_to_file(
                url, str(ckpt_path), hash_prefix=expected_sha or None
            )
        if expected_sha and _sha256(ckpt_path) != expected_sha:
            raise ValueError(f"SHA-256 mismatch for V-JEPA checkpoint: {ckpt_path}")
        raw = torch.load(ckpt_path, weights_only=True, map_location="cpu", mmap=True)
        key = loader.get("state_dict_key", "ema_encoder")
        state_src = raw.get(key, raw)
        state = {
            k.replace("module.", "").replace("backbone.", ""): v
            for k, v in state_src.items()
        }
        encoder.load_state_dict(state, strict=True)
    embed_dim = getattr(encoder, "embed_dim", 768 if "base" in cfg["name"] else 1024)
    return VJEPA2Classifier(encoder, embed_dim=embed_dim, num_classes=num_classes)


def build_model(
    name: str,
    pretrained: bool = True,
    num_classes: int = 2,
    input_size: int | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Build any of the 9 Q1 benchmark models from configs/models/<name>.yaml."""
    cfg = load_model_config(name)
    if input_size is not None:
        cfg = dict(cfg)
        cfg["input_size"] = int(input_size)
    loader = cfg["loader"]
    source = loader["source"]

    if source == "torchvision":
        import torchvision.models.video as tvv

        fn = getattr(tvv, loader["entrypoint"])
        weights = loader["weights"] if pretrained else None
        model = fn(weights=weights)
        if hasattr(model, "head"):
            if isinstance(model.head, nn.Sequential):
                in_f = model.head[-1].in_features
                model.head[-1] = nn.Linear(in_f, num_classes)
            else:
                model.head = nn.Linear(model.head.in_features, num_classes)
        return model, cfg

    if source == "pytorchvideo":
        _ensure_torchvision_functional_tensor_shim()
        from pytorchvideo.models import hub as pv_hub

        fn = getattr(pv_hub, loader["entrypoint"])
        backbone = fn(pretrained=pretrained)
        head = backbone.blocks[-1]
        head.proj = nn.Linear(head.proj.in_features, num_classes)
        head.activation = None
        if "slowfast" in loader["entrypoint"]:
            return SlowFastWrapper(backbone, alpha=int(cfg.get("alpha", 4))), cfg
        return backbone, cfg

    if source == "facebook_vjepa2":
        return _build_vjepa2(cfg, pretrained=pretrained, num_classes=num_classes), cfg

    if name in ("videomae_v2_s", "videomae_v2_b"):
        from .videomae_v2 import build_videomae_v2

        return build_videomae_v2(
            cfg, pretrained=pretrained, num_classes=num_classes, input_size=input_size
        ), cfg

    if name == "videomamba_s":
        from .videomamba import build_videomamba

        return build_videomamba(cfg, pretrained=pretrained, num_classes=num_classes), cfg

    if name == "internvideo_next_b":
        from .internvideo_next import build_internvideo_next

        return build_internvideo_next(cfg, pretrained=pretrained, num_classes=num_classes), cfg

    raise ValueError(f"Unsupported loader source '{source}' for model '{name}'")


def build_param_groups(
    model: nn.Module,
    peak_lr: float,
    weight_decay: float,
    layer_decay: float = 1.0,
) -> list[dict[str, Any]]:
    """Build AdamW parameter groups with optional layer-wise LR decay & no-WD norms/biases."""
    use_ld = layer_decay < 1.0 and hasattr(model, "get_layer_id") and hasattr(model, "num_layers")
    num_layers = int(getattr(model, "num_layers", 0)) if use_ld else 0

    groups: dict[tuple[int, float], dict[str, Any]] = {}
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        no_wd = (
            param.ndim <= 1
            or pname.endswith(".bias")
            or "norm" in pname.lower()
            or "pos_embed" in pname.lower()
            or "cls_token" in pname.lower()
            or bool(getattr(param, "_no_weight_decay", False))
        )
        wd = 0.0 if no_wd else float(weight_decay)
        if use_ld:
            lid = int(model.get_layer_id(pname))  # type: ignore[operator]
            scale = layer_decay ** max(0, (num_layers + 1) - lid)
        else:
            lid = 0
            scale = 1.0
        key = (lid, wd)
        if key not in groups:
            groups[key] = {
                "params": [],
                "lr": float(peak_lr) * scale,
                "weight_decay": wd,
                "lr_scale": scale,
            }
        groups[key]["params"].append(param)
    return list(groups.values())
