"""Full-frame deterministic transforms. Never uses RandomResizedCrop or multi-crop."""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F


class FullFrameVideoTransform:
    """Full-scene resize with optional mild train-only flip and color jitter.

    Explicitly omits RandomResizedCrop to avoid cropping peripheral CCTV fights.
    """

    def __init__(
        self,
        size: int,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        train: bool = False,
        horizontal_flip_p: float = 0.5,
        color_jitter: tuple[float, float, float] = (0.2, 0.2, 0.2),
    ) -> None:
        self.size = int(size)
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1, 1)
        self.train = train
        self.horizontal_flip_p = horizontal_flip_p
        self.color_jitter = color_jitter

    def __call__(self, frames_rgb: np.ndarray) -> torch.Tensor:
        """Convert (T, H, W, 3) uint8 RGB array to normalized (3, T, S, S) tensor."""
        if frames_rgb.ndim != 4 or frames_rgb.shape[-1] != 3:
            raise ValueError(f"Expected (T, H, W, 3) RGB frames, got {frames_rgb.shape}")
        # (T, 3, H, W) float32 in [0, 1]
        x = torch.from_numpy(frames_rgb).permute(0, 3, 1, 2).float() / 255.0
        if x.shape[-2] != self.size or x.shape[-1] != self.size:
            x = F.interpolate(
                x,
                size=(self.size, self.size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        if self.train:
            if self.horizontal_flip_p > 0 and random.random() < self.horizontal_flip_p:
                x = torch.flip(x, dims=[-1])
            b, c, s = self.color_jitter
            if b > 0 or c > 0 or s > 0:
                if b > 0:
                    x = x * random.uniform(max(0.0, 1.0 - b), 1.0 + b)
                if c > 0:
                    mean_val = x.mean(dim=(-2, -1), keepdim=True)
                    x = (x - mean_val) * random.uniform(max(0.0, 1.0 - c), 1.0 + c) + mean_val
                if s > 0:
                    gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
                    x = (x - gray) * random.uniform(max(0.0, 1.0 - s), 1.0 + s) + gray
                x = x.clamp(0.0, 1.0)
        # (3, T, S, S)
        x = x.permute(1, 0, 2, 3).contiguous()
        return (x - self.mean) / self.std
