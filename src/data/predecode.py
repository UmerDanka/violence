"""Headless pre-decoder producing one contiguous uint8 .npy memmap per (dataset, T, S).

Eliminates per-epoch H.264 decoding, CPU resize overhead, and Lustre small-file opens
during training and zero-shot evaluation. Never used by src/profile_nvdec.py, which
must decode compressed H.264 streams live.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .dataset import decode_uniform_frames_pyav, read_split_csv, resolve_video_path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _decode_and_resize(
    rel_path: str,
    num_frames: int,
    size: int,
    raw_root: Path,
    h264_root: Path,
) -> np.ndarray:
    """Decode uniform RGB frames and resize exactly matching FullFrameVideoTransform."""
    path = resolve_video_path(rel_path, raw_root, h264_root)
    rgb = decode_uniform_frames_pyav(path, num_frames)
    if rgb.shape[1] == size and rgb.shape[2] == size:
        return np.ascontiguousarray(rgb, dtype=np.uint8)
    x = torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(
        x,
        size=(size, size),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    out = (x.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    return np.ascontiguousarray(out.permute(0, 2, 3, 1).numpy())


def cache_paths(
    cache_dir: str | Path, dataset: str, num_frames: int, size: int
) -> tuple[Path, Path]:
    sub = Path(cache_dir) / f"{int(num_frames)}f_{int(size)}px"
    return sub / f"{dataset}.npy", sub / f"{dataset}_index.json"


def _index_matches(
    index_path: Path,
    npy_path: Path,
    dataset: str,
    num_frames: int,
    size: int,
    rows: list[dict[str, Any]],
) -> bool:
    if not (index_path.exists() and npy_path.exists()):
        return False
    try:
        meta = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if (
        meta.get("dataset") != dataset
        or int(meta.get("num_frames", -1)) != int(num_frames)
        or int(meta.get("size", -1)) != int(size)
        or int(meta.get("count", -1)) != len(rows)
    ):
        return False
    idx_map = meta.get("video_id_to_idx", {})
    sha_map = meta.get("sha256", {})
    for r in rows:
        vid = r["video_id"]
        if vid not in idx_map or sha_map.get(vid) != r["sha256"]:
            return False
    return True


def predecode_dataset(
    dataset: str,
    num_frames: int = 16,
    size: int = 224,
    cache_dir: str | Path = "data/decoded_cache",
    split_csv: str | Path | None = None,
    raw_root: str | Path = "data/raw",
    h264_root: str | Path = "data/h264_cache",
    workers: int = 8,
    force: bool = False,
) -> Path:
    """Pre-decode all clips in a frozen split CSV into a single uint8 .npy memmap."""
    csv_path = Path(split_csv) if split_csv else (REPO_ROOT / "data" / "splits" / f"{dataset}.csv")
    if not csv_path.exists():
        raise FileNotFoundError(f"Split CSV not found: {csv_path}")
    rows = read_split_csv(csv_path)
    npy_path, index_path = cache_paths(cache_dir, dataset, num_frames, size)
    if not force and _index_matches(index_path, npy_path, dataset, num_frames, size, rows):
        mb = npy_path.stat().st_size / (1024**2)
        print(
            f"[predecode] {dataset} ({num_frames}f {size}px): up to date ({len(rows)} clips, {mb:.1f} MB)",
            flush=True,
        )
        return npy_path

    npy_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npy = npy_path.with_suffix(".npy.tmp")
    tmp_idx = index_path.with_name(index_path.name + ".tmp")
    raw_p = Path(raw_root)
    h264_p = Path(h264_root)
    n = len(rows)

    t0 = time.perf_counter()
    mm = np.lib.format.open_memmap(
        tmp_npy,
        mode="w+",
        dtype=np.uint8,
        shape=(n, int(num_frames), int(size), int(size), 3),
    )
    video_id_to_idx: dict[str, int] = {}
    sha_map: dict[str, str] = {}

    try:
        if workers <= 1:
            for i, row in enumerate(rows):
                mm[i] = _decode_and_resize(row["rel_path"], num_frames, size, raw_p, h264_p)
                video_id_to_idx[row["video_id"]] = i
                sha_map[row["video_id"]] = row["sha256"]
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {
                    pool.submit(
                        _decode_and_resize, row["rel_path"], num_frames, size, raw_p, h264_p
                    ): (i, row)
                    for i, row in enumerate(rows)
                }
                step_log = max(1, n // 5)
                for done, fut in enumerate(as_completed(futs), start=1):
                    i, row = futs[fut]
                    mm[i] = fut.result()
                    video_id_to_idx[row["video_id"]] = i
                    sha_map[row["video_id"]] = row["sha256"]
                    if done % step_log == 0 or done == n:
                        print(
                            f"  [predecode] {dataset} {done}/{n} ({time.perf_counter() - t0:.1f}s)",
                            flush=True,
                        )
        mm.flush()
    finally:
        del mm

    meta = {
        "dataset": dataset,
        "num_frames": int(num_frames),
        "size": int(size),
        "count": n,
        "dtype": "uint8",
        "layout": "(N, T, H, W, 3)",
        "video_id_to_idx": video_id_to_idx,
        "sha256": sha_map,
    }
    tmp_idx.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp_npy, npy_path)
    os.replace(tmp_idx, index_path)
    dt = time.perf_counter() - t0
    mb = npy_path.stat().st_size / (1024**2)
    print(
        f"[OK] {dataset} ({num_frames}f {size}px): {n} clips -> {npy_path} ({mb:.1f} MB in {dt:.1f}s)",
        flush=True,
    )
    return npy_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pre-decode frozen split CSV clips into contiguous uint8 .npy memmaps"
    )
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--cache-dir", default="data/decoded_cache")
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--h264-root", default="data/h264_cache")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    for ds in args.datasets:
        predecode_dataset(
            dataset=ds,
            num_frames=args.num_frames,
            size=args.size,
            cache_dir=args.cache_dir,
            raw_root=args.raw_root,
            h264_root=args.h264_root,
            workers=args.workers,
            force=args.force,
        )


if __name__ == "__main__":
    main()
