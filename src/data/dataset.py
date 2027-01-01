"""Single-pass video clip dataset consuming frozen 11-column split CSVs."""

from __future__ import annotations

import csv
import json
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
    """Deterministic single-clip, single-full-frame dataset with optional .npy memmap cache."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        num_frames: int = 16,
        transform: FullFrameVideoTransform | None = None,
        raw_root: str | Path = "data/raw",
        h264_root: str | Path = "data/h264_cache",
        decoder: str = "pyav",
        dataset: str | None = None,
        decoded_cache_dir: str | Path | None = "data/decoded_cache",
    ) -> None:
        if decoder not in ("pyav", "nvdec"):
            raise ValueError(f"Unsupported decoder: {decoder}")
        self.rows = rows
        self.num_frames = int(num_frames)
        self.transform = transform or FullFrameVideoTransform(size=224, train=False)
        self.raw_root = Path(raw_root)
        self.h264_root = Path(h264_root)
        self.decoder = decoder
        self._cache_npy_path: Path | None = None
        self._cache_idx: dict[str, int] = {}
        self._mmap: np.ndarray | None = None

        if dataset and decoded_cache_dir is not None:
            sub = Path(decoded_cache_dir) / f"{self.num_frames}f_{self.transform.size}px"
            npy_path = sub / f"{dataset}.npy"
            idx_path = sub / f"{dataset}_index.json"
            if npy_path.exists() and idx_path.exists():
                meta = json.loads(idx_path.read_text(encoding="utf-8"))
                if (
                    int(meta.get("num_frames", -1)) == self.num_frames
                    and int(meta.get("size", -1)) == int(self.transform.size)
                ):
                    self._cache_npy_path = npy_path
                    self._cache_idx = {str(k): int(v) for k, v in meta.get("video_id_to_idx", {}).items()}

    def __len__(self) -> int:
        return len(self.rows)

    def _decode(self, path: Path) -> np.ndarray:
        if self.decoder == "nvdec":
            raise NotImplementedError(
                "Persistent PyNvVideoCodec pool runs on Linux CUDA (SACF L4/L40S) in Phase 2/4."
            )
        return decode_uniform_frames_pyav(path, self.num_frames)

    def _load_from_cache(self, video_id: str) -> np.ndarray | None:
        if self._cache_npy_path is None:
            return None
        cache_i = self._cache_idx.get(video_id)
        if cache_i is None:
            return None
        if self._mmap is None:
            # Lazily open per worker process so DataLoader never pickles an open memmap handle.
            self._mmap = np.load(self._cache_npy_path, mmap_mode="r")
        return np.array(self._mmap[cache_i], copy=True)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        row = self.rows[idx]
        rgb = self._load_from_cache(row["video_id"])
        if rgb is None:
            path = resolve_video_path(row["rel_path"], self.raw_root, self.h264_root)
            rgb = self._decode(path)
        x = self.transform(rgb)
        return x, row["label"], row["video_id"]
