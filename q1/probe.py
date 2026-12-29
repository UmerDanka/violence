"""Frozen V-JEPA 2.1 ViT-B/16 reference. Only the classifier is optimized."""

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from .common import digest

PROBE = "vjepa21_b_probe"
REPO = "facebookresearch/vjepa2:204698b45b3712590f06245fbfba32d3be539812"
WEIGHTS = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt"
SHA256 = "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d"


def load_encoder(pretrained):
    # The pinned upstream Hub helper has a localhost test URL. Load its
    # architecture only and use Meta's published HTTPS checkpoint explicitly.
    encoder, predictor = torch.hub.load(
        REPO,
        "vjepa2_1_vit_base_384",
        pretrained=False,
        trust_repo=True,
        skip_validation=True,
    )
    del predictor
    if pretrained:
        path = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS.rsplit("/", 1)[1]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            torch.hub.download_url_to_file(WEIGHTS, str(path), hash_prefix=SHA256)
        if digest(path) != SHA256:
            raise ValueError(
                "Unexpected V-JEPA checkpoint. Check the official release."
            )
        raw = torch.load(path, weights_only=True, map_location="cpu", mmap=True)[
            "ema_encoder"
        ]
        state = {
            key.replace("module.", "").replace("backbone.", ""): tensor
            for key, tensor in raw.items()
        }
        encoder.load_state_dict(state, strict=True)
    return encoder


class FrozenVideoFeatures(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, x):
        # Two-frame tubelets require an even length. Retain all 13 samples.
        if x.size(2) % 2:
            x = torch.cat((x, x[:, :, -1:]), dim=2)
        return self.encoder(x).float().mean(dim=1)


def probe_head():
    return nn.Sequential(nn.LayerNorm(768, elementwise_affine=False), nn.Linear(768, 2))


@torch.no_grad()
def embedded_dataset(encoder, clips, device, folder, part, workers):
    # Cache within a single immutable job so a restart can reuse the features.
    path = folder / f"{part}_features.pt"
    expected = [r["video_id"] for r in clips.rows]
    if path.exists():
        data = torch.load(path, weights_only=True, map_location="cpu")
        if data["ids"] != expected:
            raise ValueError("Stale feature cache")
        features = data["x"]
    else:
        batches = []
        for x, _, _ in DataLoader(
            clips, batch_size=1, shuffle=False, num_workers=workers
        ):
            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=device.type == "cuda"
            ):
                batches.append(encoder(x.to(device)).cpu())
        features = torch.cat(batches)
        if features.shape != (len(expected), 768) or not torch.isfinite(features).all():
            raise ValueError("Invalid V-JEPA embeddings")
        tmp = path.with_suffix(".tmp")
        torch.save({"ids": expected, "x": features}, tmp)
        tmp.replace(path)
    return [
        (x, r["label"], r["video_id"])
        for x, r in zip(features, clips.rows, strict=True)
    ]
