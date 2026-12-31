"""Shared paths, IO helpers, hashing, and Union-Find components for Phase 1 audit."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_DATASETS_DIR = REPO_ROOT / "configs" / "datasets"
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INCOMING_DIR = DATA_DIR / "incoming"
MANIFESTS_DIR = DATA_DIR / "manifests"
SPLITS_DIR = DATA_DIR / "splits"
H264_CACHE_DIR = DATA_DIR / "h264_cache"
CACHE_DIR = DATA_DIR / "cache"
DRAFTS_DIR = DATA_DIR / "drafts"

ALL_DATASETS: tuple[str, ...] = (
    "bus",
    "airtlab",
    "vid",
    "rwf2000",
    "scfd",
    "vioperu",
    "hockey",
)
LOCAL_VERIFIED_DATASETS: tuple[str, ...] = ("bus", "airtlab", "scfd", "vioperu")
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


def load_dataset_cfg(ds: str) -> dict[str, Any]:
    path = CONFIG_DATASETS_DIR / f"{ds}.yaml"
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def file_digest(path: Path, algorithm: str = "sha256") -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp"
    ) as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
        tmp_name = f.name
    Path(tmp_name).replace(path)


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(fieldnames)
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        delete=False,
        suffix=".tmp",
    ) as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
        tmp_name = f.name
    Path(tmp_name).replace(path)


def resolve_raw_path(row: dict[str, Any]) -> Path:
    ds_root = (RAW_DIR / row["dataset"]).resolve()
    p = (RAW_DIR / row["rel_path"]).resolve()
    if not p.is_relative_to(ds_root):
        raise ValueError(f"Path escapes dataset root: {p}")
    return p


def resolve_preferred_video(row: dict[str, Any]) -> Path:
    cached = (H264_CACHE_DIR / Path(row["rel_path"]).with_suffix(".mp4")).resolve()
    if cached.exists():
        return cached
    return resolve_raw_path(row)


def acquired_datasets() -> list[str]:
    result = []
    for ds in ALL_DATASETS:
        manifest = MANIFESTS_DIR / f"{ds}.json"
        if manifest.exists():
            result.append(ds)
    return result


def make_video_id(rel_path: str, sha256: str) -> str:
    return hashlib.sha256((rel_path + sha256).encode("utf-8")).hexdigest()[:20]


def pair_id(a: str, b: str) -> str:
    return "-".join(sorted((a, b)))


class Components:
    """Disjoint-set Union-Find linking exact SHA-256 and authoritative event groups."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.parent: dict[str, str] = {r["video_id"]: r["video_id"] for r in rows}
        seen: dict[Any, str] = {}
        for r in rows:
            vid = r["video_id"]
            keys: list[Any] = [r["sha256"]]
            for g in r.get("groups", []):
                keys.append((r["dataset"], g))
            for k in keys:
                self.join(vid, seen.setdefault(k, vid))

    def root(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def join(self, a: str, b: str) -> None:
        ra, rb = sorted((self.root(a), self.root(b)))
        self.parent[rb] = ra
