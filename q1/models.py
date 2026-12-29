import torch
import torch.nn.functional as F
from torch import nn


class MotionGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.mask = nn.Sequential(
            nn.Conv3d(2, 2, (1, 3, 3), padding=(0, 1, 1), groups=2),
            nn.Conv3d(2, 1, 1),
            nn.Sigmoid(),
        )
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        energy = []
        for lag in (1, 2):
            delta = (x[:, :, lag:] - x[:, :, :-lag]).abs().mean(1, keepdim=True)
            energy.append(F.pad(delta, (0, 0, 0, 0, 0, lag)))
        return x * (1 + self.alpha * self.mask(torch.cat(energy, dim=1)))


class DualPool(nn.Module):
    def forward(self, x):
        spatial = x.mean((-1, -2), keepdim=True)
        return (spatial.amax(2, keepdim=True) + spatial.mean(2, keepdim=True)) / 2


def build(name, pretrained=True):
    if name in ("x3d_s", "x3d_s_mg", "x3d_s_gate", "x3d_s_pool"):
        from pytorchvideo.models.hub import x3d_s

        model = x3d_s(pretrained=pretrained)
        head = model.blocks[-1]
        head.proj = nn.Linear(head.proj.in_features, 2)
        head.activation = None
        if name in ("x3d_s_mg", "x3d_s_gate"):
            model.blocks.insert(len(model.blocks) - 1, MotionGate())
        if name in ("x3d_s_mg", "x3d_s_pool"):
            head.pool.pool = DualPool()
        else:
            head.pool.pool = nn.AdaptiveAvgPool3d(1)
        return model
    from torchvision.models.video import r2plus1d_18, swin3d_t

    weights = "DEFAULT" if pretrained else None
    if name == "r2plus1d_18":
        model = r2plus1d_18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 2)
    elif name == "swin3d_t":
        model = swin3d_t(weights=weights)
        model.head = nn.Linear(model.head.in_features, 2)
    else:
        raise ValueError(name)
    return model
