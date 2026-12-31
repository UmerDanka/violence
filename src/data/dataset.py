"""Single-pass video clip dataset consuming frozen 11-column split CSVs."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
from torch.utils.data import Dataset

from .transforms import FullFrameVideoTransform

SPLIT_COLUMNS: tuple[str, ...] = (
    "video_id",
    "rel_path",
    "label",
    "cluster_id",
    "fold",
    "official_split",
    "width",
    "height",
    "fps",
    "num_frames",
    "sha256",
)


def read_split_csv(path: str | Path) -> list[dict[str, Any]]:
    csv_path = Path(path)
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != SPLIT_COLUMNS:
            raise ValueError(
                f"Invalid split CSV header in {csv_path}: {reader.fieldnames} != {SPLIT_COLUMNS}"
            )
        rows = []
        for r in reader:
            rows.append(
                {
                    "video_id": r["video_id"],
                    "rel_path": r["rel_path"],
                    "label": int(r["label"]),
                    "cluster_id": r["cluster_id"],
                    "fold": int(r["fold"]),
                    "official_split": r["official_split"],
                    "width": int(r["width"]),
                    "height": int(r["height"]),
                    "fps": float(r["fps"]),
                    "num_frames": int(r["num_frames"]),
                    "sha256": r["sha256"],
                }
            )
    return rows


def resolve_video_path(
    rel_path: str,
    raw_root: Path = Path("data/raw"),
    h264_root: Path = Path("data/h264_cache"),
) -> Path:
    """Prefer standardized H.264 High@L5.1 cache; fall back to raw clip."""
    rel = Path(rel_path)
    cached = h264_root / rel.with_suffix(".mp4")
    if cached.exists():
        return cached
    raw = raw_root / rel
    if raw.exists():
        return raw
    raise FileNotFoundError(f"Video clip not found in cache or raw: {rel_path}")


def decode_uniform_frames_pyav(path: Path, num_frames: int) -> np.ndarray:
    """Decode `num_frames` uniformly spaced RGB frames (single temporal clip)."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(stream)]
    if not frames:
        raise ValueError(f"Zero decoded frames: {path}")
    indices = np.rint(np.linspace(0, len(frames) - 1, num_frames)).astype(int)
    return np.stack([frames[i] for i in indices], axis=0)


class VideoClipDataset(Dataset):
    """Deterministic single-clip, single-full-frame dataset."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        num_frames: int = 16,
        transform: FullFrameVideoTransform | None = None,
        raw_root: str | Path = "data/raw",
        h264_root: str | Path = "data/h264_cache",
        decoder: str = "pyav",
    ) -> None:
        if decoder not in ("pyav", "nvdec"):
            raise ValueError(f"Unsupported decoder: {decoder}")
        self.rows = rows
        self.num_frames = int(num_frames)
        self.transform = transform or FullFrameVideoTransform(size=224, train=False)
        self.raw_root = Path(raw_root)
        self.h264_root = Path(h264_root)
        self.decoder = decoder

    def __len__(self) -> int:
        return len(self.rows)

    def _decode(self, path: Path) -> np.ndarray:
        if self.decoder == "nvdec":
            raise NotImplementedError(
                "Persistent PyNvVideoCodec pool runs on Linux CUDA (SACF L4/L40S) in Phase 2/4."
            )
        return decode_uniform_frames_pyav(path, self.num_frames)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        row = self.rows[idx]
        path = resolve_video_path(row["rel_path"], self.raw_root, self.h264_root)
        rgb = self._decode(path)
        x = self.transform(rgb)
        return x, row["label"], row["video_id"]
