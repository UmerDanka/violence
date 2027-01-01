"""Tier-1-only qualitative 5-keyframe failure strip exporter.

HARD ETHICAL GUARD: Calls `assert_tier1_visual_allowed(dataset)` before decoding or writing
any image. Raises PermissionError for all Tier-2/3 datasets.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .audit.dedup import decode_5_keyframes
from .data.dataset import read_split_csv, resolve_video_path
from .ethics import assert_tier1_visual_allowed, load_dataset_config


def export_strip(
    dataset: str,
    video_id: str,
    output_path: Path,
    tile_width: int = 320,
) -> Path:
    """Export a 5-keyframe horizontal strip ONLY for consented Tier-1 datasets."""
    assert_tier1_visual_allowed(dataset)
    ds_cfg = load_dataset_config(dataset)
    rows = read_split_csv(ds_cfg["split_csv"])
    match = next((r for r in rows if r["video_id"] == video_id), None)
    if match is None:
        raise ValueError(f"video_id '{video_id}' not found in {ds_cfg['split_csv']}")
    path = resolve_video_path(match["rel_path"])
    keyframes, _ = decode_5_keyframes(path)
    tiles = []
    for rgb in keyframes:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        th = max(1, round(tile_width * h / max(1, w)))
        tiles.append(cv2.resize(bgr, (tile_width, th), interpolation=cv2.INTER_AREA))
    strip = np.concatenate(tiles, axis=1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), strip):
        raise OSError(f"Failed to write strip image: {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Tier-1-only 5-keyframe strip")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tile-width", type=int, default=320)
    args = parser.parse_args()
    out = export_strip(args.dataset, args.video_id, Path(args.output), tile_width=args.tile_width)
    print(f"[viz_tier1] Saved {out.as_posix()}", flush=True)


if __name__ == "__main__":
    main()
