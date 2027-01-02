"""Phase 2-4 verification tests: metrics, cascade/Bayes, ethics, factory, and SACF queue."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.cascade_bayes import bayes_rare_event_metrics, tune_cascade_gates
from src.metrics import (
    cluster_bootstrap_ci,
    compute_binary_metrics,
    exact_mcnemar_test,
    find_validation_thresholds,
)
from src.models.factory import build_param_groups, list_model_configs, load_model_config
from src.plan_runs import build_sacf_queue
from src.train import partition_rows
from src.viz_tier1 import export_strip


def test_metrics_bootstrap_and_mcnemar() -> None:
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.45, 0.7, 0.8, 0.9, 0.95])
    clusters = np.array(["c0", "c0", "c1", "c1", "c2", "c3", "c3", "c4", "c4", "c5"])
    m = compute_binary_metrics(y, p, 0.5)
    assert m["accuracy"] == pytest.approx(0.8)
    assert 0.0 <= m["fpr_at_95_recall"] <= 1.0
    thrs = find_validation_thresholds(y, p)
    assert "youden_j" in thrs and "fixed_spec_95" in thrs
    ci = cluster_bootstrap_ci(y, p, clusters, n_resamples=200, n_auc_resamples=100, seed=42)
    assert ci["accuracy"]["ci95_low"] <= m["accuracy"] <= ci["accuracy"]["ci95_high"]
    assert "roc_auc" in ci
    mc = exact_mcnemar_test(y, (p >= 0.5).astype(int), y)
    assert mc["b_only_correct"] == 2 and mc["a_only_correct"] == 0


def test_bayes_rare_event_and_cascade_gates() -> None:
    br = bayes_rare_event_metrics(sensitivity=0.95, specificity=0.99, prevalences=(0.01, 0.001))
    assert br["pi_0.01"]["false_alarms_per_1k"] == pytest.approx(9.9, abs=0.05)
    assert 0.48 < br["pi_0.01"]["ppv"] < 0.50
    assert br["pi_0.001"]["false_alarms_per_1k"] == pytest.approx(9.99, abs=0.05)
    # Cascade test
    yv = np.array([0] * 10 + [1] * 10)
    p1 = np.array([0.05] * 8 + [0.45, 0.55] + [0.45, 0.55] + [0.95] * 8)
    p2 = np.array([0.05] * 10 + [0.95] * 10)
    lo, hi = tune_cascade_gates(yv, p1, p2, max_f1_drop=0.005)
    assert 0.0 <= lo <= hi <= 1.0
    esc = (p1 >= lo) & (p1 <= hi)
    assert esc.mean() < 1.0


def test_viz_tier1_blocks_tier2_tier3(tmp_path: Path) -> None:
    for ds in ("rwf2000", "scfd", "vioperu", "hockey"):
        with pytest.raises(PermissionError):
            export_strip(ds, "fake_id", tmp_path / f"{ds}.png")


def test_factory_configs_and_layer_decay_param_groups() -> None:
    assert len(list_model_configs(wave=1)) == 7
    assert len(list_model_configs(wave=2)) == 2
    assert len(list_model_configs(wave=3)) == 1
    with pytest.raises(ValueError, match="dropped"):
        load_model_config("x3d_s")

    from src.models.videomae_v2 import VideoMAEv2Classifier

    model = VideoMAEv2Classifier(embed_dim=384, depth=12, num_heads=6, num_classes=2)
    groups = build_param_groups(model, peak_lr=1e-4, weight_decay=0.05, layer_decay=0.75)
    lrs = sorted({round(g["lr"], 8) for g in groups})
    assert len(lrs) > 2
    assert any(g["weight_decay"] == 0.0 for g in groups)
    assert any(g["weight_decay"] == 0.05 for g in groups)


def test_plan_runs_counts_6_and_7_datasets() -> None:
    q6 = build_sacf_queue(include_vid=False)
    assert q6["counts_by_phase"]["wave1"] == 7 * 6 * 5
    assert q6["counts_by_phase"]["wave2"] == 2 * 6 * 5
    assert q6["counts_by_phase"]["e1_official"] == 9 * 1 * 4
    assert q6["counts_by_phase"]["e3_res_control"] == 5
    assert q6["counts_by_phase"]["wave3_ceiling"] == 10

    q7 = build_sacf_queue(include_vid=True)
    assert q7["counts_by_phase"]["wave1"] == 7 * 7 * 5
    assert q7["counts_by_phase"]["wave2"] == 2 * 7 * 5


def test_partition_rows_rotating_60_20_20_and_official() -> None:
    rows = [{"video_id": f"v{k}_{i}", "fold": k} for k in range(5) for i in range(10)]
    tr, va, te = partition_rows(rows, fold=0, split_mode="grouped")
    assert (len(tr), len(va), len(te)) == (30, 10, 10)
    assert {r["fold"] for r in te} == {0}
    assert {r["fold"] for r in va} == {1}
    assert {r["fold"] for r in tr} == {2, 3, 4}

    tr_o, va_o, te_o = partition_rows(rows, fold=2, split_mode="official")
    assert {r["fold"] for r in te_o} == {0}
    assert {r["fold"] for r in va_o} == {3}
    assert {r["fold"] for r in tr_o} == {1, 2, 4}


def test_sacf_worker_dry_run() -> None:
    import subprocess
    import sys

    res = subprocess.run(
        [
            sys.executable,
            "scripts/run_sacf_worker.py",
            "--phase",
            "wave1",
            "--shard",
            "0/4",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0
    assert "src.train" in res.stdout


def test_predecode_and_dataset_memmap_cache_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import csv

    import src.data.predecode as predecode_mod
    from src.data.dataset import SPLIT_COLUMNS, VideoClipDataset

    split_csv = tmp_path / "toy.csv"
    rows = [
        {
            "video_id": "v0",
            "rel_path": "toy/v0.mp4",
            "label": 0,
            "cluster_id": "c0",
            "fold": 0,
            "official_split": "",
            "width": 64,
            "height": 48,
            "fps": 25.0,
            "num_frames": 8,
            "sha256": "aaa",
        },
        {
            "video_id": "v1",
            "rel_path": "toy/v1.mp4",
            "label": 1,
            "cluster_id": "c1",
            "fold": 1,
            "official_split": "",
            "width": 64,
            "height": 48,
            "fps": 25.0,
            "num_frames": 8,
            "sha256": "bbb",
        },
    ]
    with split_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SPLIT_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    fake_frame = np.full((48, 64, 3), 127, dtype=np.uint8)

    def _fake_decode(_path: Path, num_frames: int) -> np.ndarray:
        return np.repeat(fake_frame[None, ...], num_frames, axis=0)

    monkeypatch.setattr(predecode_mod, "resolve_video_path", lambda rel, *_a: Path(rel))
    monkeypatch.setattr(predecode_mod, "decode_uniform_frames_pyav", _fake_decode)

    cache_dir = tmp_path / "decoded_cache"
    npy_path = predecode_mod.predecode_dataset(
        dataset="toy",
        num_frames=4,
        size=32,
        cache_dir=cache_dir,
        split_csv=split_csv,
        workers=1,
    )
    assert npy_path.exists()

    from src.data.transforms import FullFrameVideoTransform

    ds = VideoClipDataset(
        rows,
        num_frames=4,
        transform=FullFrameVideoTransform(size=32, train=False),
        dataset="toy",
        decoded_cache_dir=cache_dir,
        raw_root=tmp_path / "missing_raw",
        h264_root=tmp_path / "missing_h264",
    )
    x, lbl, vid = ds[1]
    assert x.shape == (3, 4, 32, 32)
    assert lbl == 1 and vid == "v1"


def test_run_sacf_worker_auto_batch_size() -> None:
    from scripts.run_sacf_worker import resolve_batch_size

    assert resolve_batch_size({"model": "vjepa_2_1_l", "input_size": 384}, "auto") == 4
    assert resolve_batch_size({"model": "internvideo_next_b", "input_size": None}, "auto") == 4
    assert resolve_batch_size({"model": "vjepa_2_1_b", "input_size": None}, "auto") == 8
    assert resolve_batch_size({"model": "vjepa_2_1_b", "input_size": 224}, "auto") == 16
    assert resolve_batch_size({"model": "videomae_v2_s", "input_size": None}, "auto") == 16
    assert resolve_batch_size({"model": "videomamba_s", "input_size": None}, "auto") == 8
    assert resolve_batch_size({"model": "r2plus1d_r50", "input_size": None}, "auto") == 16
    assert resolve_batch_size({"model": "csn_r101", "input_size": None}, "auto") == 16
    assert resolve_batch_size({"model": "videomae_v2_s", "input_size": None}, "4") == 4


def test_build_param_groups_respects_no_weight_decay_attr_and_cls_token() -> None:
    import torch
    from torch import nn

    class ToyMamba(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.cls_token = nn.Parameter(torch.zeros(1, 1, 8))
            self.A_log = nn.Parameter(torch.zeros(16, 4))
            self.A_log._no_weight_decay = True  # type: ignore[attr-defined]
            self.proj = nn.Linear(8, 8, bias=False)

    model = ToyMamba()
    groups = build_param_groups(model, peak_lr=5e-5, weight_decay=0.05, layer_decay=1.0)
    wd_map = {id(p): g["weight_decay"] for g in groups for p in g["params"]}
    assert wd_map[id(model.cls_token)] == 0.0
    assert wd_map[id(model.A_log)] == 0.0
    assert wd_map[id(model.proj.weight)] == 0.05


def test_mamba_inner_fn_no_out_proj_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    import torch

    from src.models.videomamba import _mamba_inner_fn_no_out_proj

    seen: dict[str, object] = {}

    def _fake_conv1d(x, w, b, activation=None):
        seen["conv_activation"] = activation
        seen["conv_x_contig"] = x.is_contiguous()
        seen["conv_w_shape"] = tuple(w.shape)
        return x

    def _fake_scan(x, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=True):
        seen["scan_shapes"] = (
            tuple(x.shape),
            tuple(delta.shape),
            tuple(A.shape),
            tuple(B.shape),
            tuple(C.shape),
            tuple(z.shape),
        )
        seen["scan_A_dtype"] = A.dtype
        seen["delta"] = delta.clone()
        return x * z

    cc_mod = types.ModuleType("causal_conv1d")
    cc_mod.causal_conv1d_fn = _fake_conv1d  # type: ignore[attr-defined]
    ssi_mod = types.ModuleType("mamba_ssm.ops.selective_scan_interface")
    ssi_mod.selective_scan_fn = _fake_scan  # type: ignore[attr-defined]
    mamba_mod = types.ModuleType("mamba_ssm")
    ops_mod = types.ModuleType("mamba_ssm.ops")

    monkeypatch.setitem(sys.modules, "causal_conv1d", cc_mod)
    monkeypatch.setitem(sys.modules, "mamba_ssm", mamba_mod)
    monkeypatch.setitem(sys.modules, "mamba_ssm.ops", ops_mod)
    monkeypatch.setitem(sys.modules, "mamba_ssm.ops.selective_scan_interface", ssi_mod)

    b, d_inner, seqlen, d_state, dt_rank = 2, 16, 12, 4, 2
    xz = torch.randn(b, seqlen, 2 * d_inner).transpose(1, 2)
    assert not xz.is_contiguous()
    x_proj_w = torch.randn(dt_rank + 2 * d_state, d_inner)
    delta_proj_w = torch.randn(d_inner, dt_rank)
    y = _mamba_inner_fn_no_out_proj(
        xz,
        torch.randn(d_inner, 1, 4),
        torch.randn(d_inner),
        x_proj_w,
        delta_proj_w,
        torch.randn(d_inner, d_state, dtype=torch.float32),
        D=torch.ones(d_inner, dtype=torch.float32),
        delta_bias=torch.zeros(d_inner, dtype=torch.float32),
    )
    assert y.shape == (b, d_inner, seqlen)
    assert seen["conv_activation"] == "silu"
    assert seen["conv_x_contig"] is True
    assert seen["conv_w_shape"] == (d_inner, 4)
    assert seen["scan_A_dtype"] == torch.float32
    assert seen["scan_shapes"] == (
        (b, d_inner, seqlen),
        (b, d_inner, seqlen),
        (d_inner, d_state),
        (b, d_state, seqlen),
        (b, d_state, seqlen),
        (b, d_inner, seqlen),
    )
    # Verify per-batch delta matches direct per-sample linear projection (no batch/channel mixup)
    x_in, _ = xz.contiguous().chunk(2, dim=1)
    for bi in range(b):
        ref_dbl = torch.nn.functional.linear(x_in[bi].t(), x_proj_w)
        ref_delta = delta_proj_w @ ref_dbl[:, :dt_rank].t()
        assert torch.allclose(seen["delta"][bi], ref_delta, atol=1e-5)  # type: ignore[index]

    # Also test flipped sequence (backward branch)
    y_flip = _mamba_inner_fn_no_out_proj(
        xz.flip([-1]),
        torch.randn(d_inner, 1, 4),
        torch.randn(d_inner),
        x_proj_w,
        delta_proj_w,
        torch.randn(d_inner, d_state, dtype=torch.float32),
    )
    assert y_flip.shape == (b, d_inner, seqlen)
