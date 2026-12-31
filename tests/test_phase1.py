"""Phase 1 verification tests: ethics guards, YAML configs, dropped-direction bans, splits."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest
import yaml

from src.data.dataset import SPLIT_COLUMNS
from src.ethics import ALL_DATASETS, METRICS_ONLY_DATASETS, TIER1_DATASETS, assert_tier1_visual_allowed
from src.models.factory import load_model_config

REPO_ROOT = Path(__file__).resolve().parent.parent
FORBIDDEN_TOKENS = ("x3d_s", "x3d-s", "ap_sar", "ap-sar", "mg_stf", "mg-stf", "ubi_fights", "ubi-fights")


def test_tier1_ethics_allows_only_tier1() -> None:
    for ds in TIER1_DATASETS:
        assert_tier1_visual_allowed(ds)
        assert_tier1_visual_allowed(ds, dataset_tier=1)
        with pytest.raises(PermissionError):
            assert_tier1_visual_allowed(ds, dataset_tier=2)


@pytest.mark.parametrize("ds", sorted(METRICS_ONLY_DATASETS))
def test_tier2_tier3_visual_export_blocked(ds: str) -> None:
    with pytest.raises(PermissionError):
        assert_tier1_visual_allowed(ds)
    with pytest.raises(PermissionError):
        assert_tier1_visual_allowed(ds, dataset_tier=1)


def test_all_7_dataset_yamls_valid_and_clean() -> None:
    ds_dir = REPO_ROOT / "configs" / "datasets"
    found = {p.stem for p in ds_dir.glob("*.yaml")}
    assert found == set(ALL_DATASETS)
    total_clips = 0
    for p in sorted(ds_dir.glob("*.yaml")):
        raw = p.read_text(encoding="utf-8").lower()
        for tok in FORBIDDEN_TOKENS:
            assert tok not in raw, f"Forbidden token '{tok}' in {p}"
        cfg = yaml.safe_load(raw)
        assert cfg["dataset_tier"] in (1, 2, 3)
        assert cfg["allow_visual_export"] is (cfg["dataset_tier"] == 1)
        total_clips += int(cfg["expected_clips"])
    assert total_clips == 8350


def test_all_9_model_yamls_valid_and_no_dropped_directions() -> None:
    m_dir = REPO_ROOT / "configs" / "models"
    files = sorted(m_dir.glob("*.yaml"))
    assert len(files) == 9
    deployable = []
    for p in files:
        text = p.read_text(encoding="utf-8").lower()
        for tok in FORBIDDEN_TOKENS:
            assert tok not in text, f"Forbidden token '{tok}' in {p}"
        cfg = yaml.safe_load(text)
        if cfg["deployable_le_100m"]:
            assert float(cfg["params_m"]) <= 100.0
            deployable.append(cfg["name"])
    assert len(deployable) == 8


def test_factory_rejects_dropped_models() -> None:
    for name in ("x3d_s", "mg_stf", "x3d_s_mg"):
        with pytest.raises(ValueError, match="dropped"):
            load_model_config(name)


def test_training_yaml_guardrails() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "training.yaml").read_text(encoding="utf-8"))
    assert cfg["augmentation"]["random_resized_crop"] is False
    assert cfg["inference"]["multi_crop"] is False
    assert cfg["inference"]["temporal_clips"] == 1
    assert cfg["inference"]["spatial_crops"] == 1
    assert cfg["early_stopping"]["monitor"] == "val_macro_f1"
    assert cfg["early_stopping"]["tie_break"] == "val_ce_loss"
    assert cfg["early_stopping"]["patience"] == 7
    assert cfg["schedule"]["epochs"] == 25


def test_frozen_splits_have_11_columns_and_zero_group_leakage() -> None:
    splits_dir = REPO_ROOT / "data" / "splits"
    csvs = [p for p in splits_dir.glob("*.csv") if p.name != "cross_dataset_exclude.csv"]
    for p in csvs:
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            assert tuple(reader.fieldnames or ()) == SPLIT_COLUMNS
            rows = list(reader)
        assert len(rows) > 0
        if not p.name.endswith("_official.csv"):
            cluster_folds: dict[str, set[str]] = {}
            for r in rows:
                cluster_folds.setdefault(r["cluster_id"], set()).add(r["fold"])
            leaked = {cid: fs for cid, fs in cluster_folds.items() if len(fs) > 1}
            assert not leaked, f"Cluster leakage in {p}: {len(leaked)} clusters"


def test_tracked_manifests_and_splits_have_no_absolute_paths() -> None:
    forbidden = ("C:/", "C:\\", "c:/", "c:\\", "/Users/", "Users/")
    for folder in (REPO_ROOT / "data" / "manifests", REPO_ROOT / "data" / "splits"):
        if not folder.exists():
            continue
        for p in sorted(folder.iterdir()):
            if p.suffix not in (".json", ".csv"):
                continue
            text = p.read_text(encoding="utf-8")
            for tok in forbidden:
                assert tok not in text, f"Absolute path fragment '{tok}' found in {p}"
