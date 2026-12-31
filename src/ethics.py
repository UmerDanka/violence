"""Hard Two-Tier ethical governance checks for visual exports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_CONFIG_DIR = REPO_ROOT / "configs" / "datasets"

TIER1_DATASETS: frozenset[str] = frozenset({"bus", "airtlab", "vid"})
METRICS_ONLY_DATASETS: frozenset[str] = frozenset(
    {"rwf2000", "scfd", "vioperu", "hockey"}
)
ALL_DATASETS: tuple[str, ...] = (
    "bus",
    "airtlab",
    "vid",
    "rwf2000",
    "scfd",
    "vioperu",
    "hockey",
)


def load_dataset_config(dataset_name: str) -> dict[str, Any]:
    path = DATASET_CONFIG_DIR / f"{dataset_name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Unknown dataset config: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def assert_tier1_visual_allowed(
    dataset_name: str, dataset_tier: int | None = None
) -> None:
    """Block any frame export, thumbnail, or visual overlay outside Tier 1."""
    cfg = load_dataset_config(dataset_name)
    cfg_tier = int(cfg["dataset_tier"])
    allow_export = bool(cfg.get("allow_visual_export", False))
    effective_tier = cfg_tier if dataset_tier is None else int(dataset_tier)

    if effective_tier != 1 or cfg_tier != 1:
        raise PermissionError(
            f"Visual export blocked for '{dataset_name}' "
            f"(dataset_tier={effective_tier}, config_tier={cfg_tier}). "
            "Only consented Tier-1 datasets (bus, airtlab, vid) permit image export."
        )
    if dataset_name not in TIER1_DATASETS or not allow_export:
        raise PermissionError(
            f"Visual export blocked: '{dataset_name}' is not authorized in TIER1_DATASETS."
        )
