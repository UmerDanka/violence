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
        assert cfg["capture_setting"] in ("staged", "unstaged")
        total_clips += int(cfg["expected_clips"])
    assert total_clips == 8350


def test_all_10_model_yamls_valid_and_no_dropped_directions() -> None:
    m_dir = REPO_ROOT / "configs" / "models"
    files = sorted(m_dir.glob("*.yaml"))
    assert len(files) == 10
    deployable = []
    for p in files:
        text = p.read_text(encoding="utf-8").lower()
        for tok in FORBIDDEN_TOKENS:
            assert tok not in text, f"Forbidden token '{tok}' in {p}"
        cfg = yaml.safe_load(text)
        if cfg["deployable_le_100m"]:
            assert float(cfg["params_m"]) <= 100.0
            deployable.append(cfg["name"])
    assert len(deployable) == 9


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
    csvs = [
        p
        for p in splits_dir.glob("*.csv")
        if not p.name.startswith("cross_dataset_exclude")
    ]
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


def test_bus_and_vioperu_fold0_match_official_test() -> None:
    for ds, test_tag, exp_n in (("bus", "test", 280), ("vioperu", "val", 56)):
        p = REPO_ROOT / "data" / "splits" / f"{ds}.csv"
        with p.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        f0 = [r for r in rows if r["fold"] == "0"]
        off = [r for r in rows if r["official_split"] == test_tag]
        assert len(f0) == exp_n
        assert {r["video_id"] for r in f0} == {r["video_id"] for r in off}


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


def test_temporal_deltas_zero_safe_no_nan() -> None:
    import numpy as np

    from src.audit.dedup import compute_temporal_deltas

    # Static clip (identical keyframes) + dynamic clip
    embs = np.zeros((2, 5, 8), dtype=np.float32)
    embs[0, :, 0] = 1.0
    for t in range(5):
        v = np.zeros(8, dtype=np.float32)
        v[t] = 1.0
        embs[1, t] = v
    deltas = compute_temporal_deltas(embs)
    assert deltas.shape == (2, 4, 8)
    assert np.isfinite(deltas).all()
    assert np.allclose(deltas[0], 0.0)
    norms_dyn = np.linalg.norm(deltas[1], axis=-1)
    assert np.allclose(norms_dyn, 1.0, atol=1e-5)


def test_calibration_sample_excludes_tier2_tier3() -> None:
    from src.audit.calibrate import build_calibration_sample

    pairs = [
        {"id": "p1", "a": "a1", "b": "b1", "dataset_a": "vioperu", "dataset_b": "vioperu", "is_cross_dataset": False, "zone": "review_candidate", "dup_score": 0.9},
        {"id": "p2", "a": "a2", "b": "b2", "dataset_a": "hockey", "dataset_b": "hockey", "is_cross_dataset": False, "zone": "auto_link", "dup_score": 0.99},
        {"id": "p3", "a": "a3", "b": "b3", "dataset_a": "bus", "dataset_b": "rwf2000", "is_cross_dataset": True, "zone": "review_candidate", "dup_score": 0.85},
        {"id": "p4", "a": "a4", "b": "b4", "dataset_a": "bus", "dataset_b": "bus", "is_cross_dataset": False, "zone": "auto_link", "dup_score": 0.96},
        {"id": "p5", "a": "a5", "b": "b5", "dataset_a": "airtlab", "dataset_b": "airtlab", "is_cross_dataset": False, "zone": "review_candidate", "dup_score": 0.65},
    ]
    lookup = {
        "a4": {"official_split": "train"},
        "b4": {"official_split": "test"},
        "a5": {"official_split": ""},
        "b5": {"official_split": ""},
    }
    sample = build_calibration_sample(pairs, lookup, n_total=10, seed=42)
    ids = {p["id"] for p in sample}
    assert ids == {"p4", "p5"}


def test_calibration_fit_selects_leakage_averse_threshold() -> None:
    from src.audit.calibrate import create_review_app, fit_calibration

    sample_pairs = [
        {"id": f"pos_{i}", "dup_score": 0.70 + 0.03 * i, "zone": "auto_link" if i >= 4 else "review_candidate", "stratum": "high_review"}
        for i in range(6)
    ] + [
        {"id": f"neg_{i}", "dup_score": 0.20 + 0.06 * i, "zone": "background_only", "stratum": "hard_negative_bg"}
        for i in range(6)
    ]
    labels = {f"pos_{i}": {"decision": "duplicate"} for i in range(6)} | {
        f"neg_{i}": {"decision": "same_scene" if i < 3 else "different"} for i in range(6)
    }
    report = fit_calibration(sample_pairs, labels, target_recall=0.98)
    assert report["positive_duplicate"] == 6
    assert report["negative_same_scene"] == 3
    assert report["negative_different"] == 3
    assert report["negative_total"] == 6
    assert report["metrics_at_tau_star"]["recall"] >= 0.98
    assert report["metrics_at_tau_star"]["precision"] == 1.0
    assert report["roc_auc"] == 1.0
    assert report["auto_link_audit"]["precision"] == 1.0
    assert report["same_scene_hard_negative_audit"]["total"] == 3
    assert report["same_scene_hard_negative_audit"]["rejection_rate"] == 1.0

    # Ensure /video/<id> strictly returns 404 for unknown/non-Tier-1 IDs.
    app = create_review_app()
    client = app.test_client()
    resp = client.get("/video/nonexistent_tier2_id")
    assert resp.status_code == 404


def test_calibration_fit_negative_ceiling_when_zero_positives() -> None:
    from src.audit.calibrate import fit_calibration

    sample_pairs = [
        {"id": f"n{i}", "dup_score": 0.40 + 0.03 * i, "zone": "review_candidate", "stratum": "gray_zone"}
        for i in range(12)
    ]
    labels = {f"n{i}": {"decision": "different"} for i in range(12)}
    report = fit_calibration(sample_pairs, labels, target_recall=0.98)
    assert report["calibration_mode"] == "empirical_negative_ceiling"
    assert report["positive_duplicate"] == 0
    assert report["tau_star"] == 0.75
    assert report["metrics_at_tau_star"]["fpr"] == 0.0
    assert 0.0 < report["clopper_pearson_95_upper_residual_rate"] < 0.25


def test_stress_test_blocks_tier2_tier3() -> None:
    from src.audit.stress_test import run_benchmark

    for ds in ("rwf2000", "scfd", "vioperu", "hockey"):
        with pytest.raises(PermissionError):
            run_benchmark(datasets=(ds,), n_per_dataset=1)


def test_calibration_artifact_and_rwf2000_splits() -> None:
    import json

    cal_path = REPO_ROOT / "data" / "manifests" / "dedup_calibration.json"
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    assert cal["labeled_pairs"] == 150
    assert cal["clopper_pearson_95_upper_residual_rate"] < 0.02
    assert cal["bus_cross_cam_spot_check"]["reviewed"] == 20
    assert (REPO_ROOT / "data" / "splits" / "rwf2000.csv").exists()
    assert (REPO_ROOT / "data" / "splits" / "rwf2000_official.csv").exists()
    assert (REPO_ROOT / "data" / "splits" / "cross_dataset_exclude_conservative.csv").exists()
