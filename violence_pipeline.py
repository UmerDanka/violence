#!/usr/bin/env python3
"""
End-to-End Workflow: Dataset-Informed Spatial Resolution Selection for
Efficient RGB-Only Violence Detection (X3D-S).

Subcommands:
    analyze   - Inspect dataset spatial distributions and apply the two-case
                resolution selection heuristic (Equations 1-3).
    train     - Train and evaluate Kinetics-400 pretrained RGB-only X3D-S under
                80/20, 70/10/20 held-out, or direct 5-fold protocols.
    benchmark - Measure mean and p95 end-to-end latency (CPU vs. NVIDIA NVDEC)
                across RWF-2000 resolutions (batch size 1, FP16).
    infer     - Run single-clip violence detection inference with a saved model.
"""

import argparse
import csv
import math
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset

# ---------------------------------------------------------------------------
# Constants matching Chapter 3 of the Final Report
# ---------------------------------------------------------------------------
VIDEO_EXTS = {".avi", ".mp4", ".mkv", ".mov", ".mpg", ".mpeg"}
STANDARD_RATIOS: List[Tuple[int, int]] = [
    (1, 1),
    (5, 4),
    (4, 3),
    (3, 2),
    (16, 10),
    (16, 9),
]
RWF_RESOLUTIONS: List[Tuple[int, int]] = [
    (160, 160),
    (224, 224),
    (320, 240),
    (480, 320),
    (640, 360),
    (1280, 720),
]
KINETICS_MEAN = 0.45
KINETICS_STD = 0.225
NUM_FRAMES = 13


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Dataset discovery & Stage 1: Two-Case Resolution Heuristic (Equations 1-3)
# ---------------------------------------------------------------------------
def discover_videos(data_dir: Path) -> Tuple[List[Path], List[int]]:
    """
    Expects binary class folders under data_dir, e.g.:
        Fight / NonFight, Violence / NonViolence, or 1 / 0.
    """
    pos_names = {"fight", "violence", "violent", "1"}
    neg_names = {"nonfight", "non-fight", "nonviolence", "non-violence", "nonviolent", "0"}

    paths: List[Path] = []
    labels: List[int] = []
    for sub in sorted(data_dir.iterdir()):
        if not sub.is_dir():
            continue
        name = sub.name.lower().replace(" ", "").replace("_", "")
        if name in pos_names:
            label = 1
        elif name in neg_names:
            label = 0
        else:
            continue
        for f in sorted(sub.rglob("*")):
            if f.suffix.lower() in VIDEO_EXTS:
                paths.append(f)
                labels.append(label)
    if not paths:
        raise FileNotFoundError(
            f"No videos found under {data_dir}. Expected Fight/NonFight or Violence/NonViolence subfolders."
        )
    return paths, labels


def reduced_ratio(w: int, h: int) -> Tuple[int, int]:
    g = math.gcd(w, h)
    return w // g, h // g


def select_resolution_heuristic(dims: Sequence[Tuple[int, int]]) -> Dict[str, object]:
    """
    Implements the two-case heuristic from Section 3.2.2 (Equations 1-3):
      - Case 1 (>50% majority aspect ratio): mode (W, H) within majority group
        (ties broken by smallest pixel area W*H).
      - Case 2 (no majority >50%): median (W_m, H_m) -> nearest standard ratio
        a:b in R -> stride-32 aligned floor multiple k.
    """
    n = len(dims)
    ratio_groups: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
    for w, h in dims:
        ratio_groups[reduced_ratio(w, h)].append((w, h))

    top_ratio, top_dims = max(ratio_groups.items(), key=lambda kv: len(kv[1]))
    top_share = len(top_dims) / n

    widths = [w for w, _ in dims]
    heights = [h for _, h in dims]
    w_m = float(np.median(widths))
    h_m = float(np.median(heights))

    if top_share > 0.50:
        counts = Counter(top_dims)
        max_freq = max(counts.values())
        candidates = [wh for wh, c in counts.items() if c == max_freq]
        w_s, h_s = min(candidates, key=lambda wh: wh[0] * wh[1])
        return {
            "case": 1,
            "majority_ratio": f"{top_ratio[0]}:{top_ratio[1]}",
            "majority_share_pct": round(top_share * 100, 2),
            "median_wh": (w_m, h_m),
            "selected_wh": (w_s, h_s),
        }

    r_m = w_m / h_m
    a, b = min(STANDARD_RATIOS, key=lambda ab: abs((ab[0] / ab[1]) - r_m))
    k = max(1, math.floor(min(w_m / (32 * a), h_m / (32 * b))))
    w_s, h_s = 32 * a * k, 32 * b * k
    return {
        "case": 2,
        "majority_ratio": f"{top_ratio[0]}:{top_ratio[1]}",
        "majority_share_pct": round(top_share * 100, 2),
        "median_wh": (w_m, h_m),
        "nearest_std_ratio": f"{a}:{b}",
        "k": k,
        "selected_wh": (w_s, h_s),
    }


def cmd_analyze(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    paths, labels = discover_videos(data_dir)
    dims: List[Tuple[int, int]] = []
    frame_counts: List[int] = []
    durations: List[float] = []

    for p in paths:
        cap = cv2.VideoCapture(str(p))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        cap.release()
        if w > 0 and h > 0:
            dims.append((w, h))
            frame_counts.append(n_frames)
            if fps > 0:
                durations.append(n_frames / fps)

    result = select_resolution_heuristic(dims)
    mode_wh, mode_cnt = Counter(dims).most_common(1)[0]
    print(f"Dataset directory : {data_dir}")
    print(f"Videos            : {len(dims)} (Violence={sum(labels)}, Non-violence={len(labels)-sum(labels)})")
    print(f"Mean frames       : {np.mean(frame_counts):.2f}")
    if durations:
        print(f"Mean duration (s) : {np.mean(durations):.2f}")
    print(f"Mode resolution   : {mode_wh[0]} x {mode_wh[1]} ({mode_cnt / len(dims) * 100:.2f}%)")
    print(f"Top aspect ratio  : {result['majority_ratio']} ({result['majority_share_pct']:.2f}%)")
    print(f"Median (W, H)     : {result['median_wh'][0]:.1f} x {result['median_wh'][1]:.1f}")
    print(f"Heuristic branch  : Case {result['case']}")
    if result["case"] == 2:
        print(f"Nearest std ratio : {result['nearest_std_ratio']} (k={result['k']})")
    print(f"Selected input    : {result['selected_wh'][0]} x {result['selected_wh'][1]}")


# ---------------------------------------------------------------------------
# Frame Sampling (Equations 4 & 5) & Dataset
# ---------------------------------------------------------------------------
def sample_indices(num_total_frames: int, sampling: str, is_train: bool) -> np.ndarray:
    if num_total_frames <= 0:
        return np.zeros(NUM_FRAMES, dtype=int)
    if sampling == "stride11":
        # Equation (5): f_i = s + 11 * i, i = 0..12
        max_start = max(0, num_total_frames - 1 - 11 * (NUM_FRAMES - 1))
        if is_train:
            s = random.randint(0, max_start) if max_start > 0 else 0
        else:
            s = min(8, max_start)
        idx = np.array([min(s + 11 * i, num_total_frames - 1) for i in range(NUM_FRAMES)], dtype=int)
        return idx
    # Equation (4): uniform sampling including first and last frames
    return np.round(np.linspace(0, num_total_frames - 1, NUM_FRAMES)).astype(int)


def decode_video_cpu(path: Path, width: int, height: int, sampling: str, is_train: bool) -> torch.Tensor:
    cap = cv2.VideoCapture(str(path))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n_frames <= 0:
        frames_all = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames_all.append(fr)
        cap.release()
        n_frames = len(frames_all)
        idxs = sample_indices(n_frames, sampling, is_train)
        selected = [frames_all[i] for i in idxs] if n_frames > 0 else [np.zeros((height, width, 3), dtype=np.uint8)] * NUM_FRAMES
    else:
        idxs = sample_indices(n_frames, sampling, is_train)
        target_set = set(idxs.tolist())
        grabbed: Dict[int, np.ndarray] = {}
        cur = 0
        last_valid = None
        while cur <= idxs[-1]:
            ok, fr = cap.read()
            if not ok:
                break
            last_valid = fr
            if cur in target_set:
                grabbed[cur] = fr
            cur += 1
        cap.release()
        fallback = last_valid if last_valid is not None else np.zeros((height, width, 3), dtype=np.uint8)
        selected = [grabbed.get(int(i), fallback) for i in idxs]

    processed = []
    for fr in selected:
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
        processed.append(resized)
    arr = np.stack(processed, axis=0).astype(np.float32) / 255.0  # (T, H, W, C)
    tensor = torch.from_numpy(arr).permute(3, 0, 1, 2)  # (C, T, H, W)
    if is_train and random.random() < 0.5:
        tensor = torch.flip(tensor, dims=[3])
    tensor = (tensor - KINETICS_MEAN) / KINETICS_STD
    return tensor


class ViolenceClipDataset(Dataset):
    def __init__(
        self,
        paths: Sequence[Path],
        labels: Sequence[int],
        width: int,
        height: int,
        sampling: str = "uniform",
        is_train: bool = False,
    ) -> None:
        self.paths = list(paths)
        self.labels = list(labels)
        self.width = width
        self.height = height
        self.sampling = sampling
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        clip = decode_video_cpu(self.paths[idx], self.width, self.height, self.sampling, self.is_train)
        return clip, self.labels[idx]


# ---------------------------------------------------------------------------
# Model & Training Strategy (Sections 3.3.1 - 3.3.3)
# ---------------------------------------------------------------------------
def build_x3d_s(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    model = torch.hub.load("facebookresearch/pytorchvideo", "x3d_s", pretrained=pretrained)
    in_features = model.blocks[-1].proj.in_features
    model.blocks[-1].proj = nn.Linear(in_features, num_classes)
    return model


def batch_and_accum_for_resolution(width: int, height: int, effective_bs: int = 8) -> Tuple[int, int]:
    """Matches Section 3.3.2 GPU memory batching while holding effective batch size = 8."""
    pixels = width * height
    if pixels >= 1280 * 720:
        return 2, max(1, effective_bs // 2)
    if pixels >= 480 * 320:
        return 4, max(1, effective_bs // 4)
    return effective_bs, 1


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    preds_all: List[int] = []
    labels_all: List[int] = []
    total_loss = 0.0
    total_n = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x)
            loss = criterion(logits, y)
        preds = logits.argmax(dim=1)
        preds_all.extend(preds.cpu().tolist())
        labels_all.extend(y.cpu().tolist())
        total_loss += loss.item() * y.size(0)
        total_n += y.size(0)

    return {
        "loss": total_loss / max(1, total_n),
        "accuracy": accuracy_score(labels_all, preds_all) * 100.0,
        "precision": precision_score(labels_all, preds_all, zero_division=0) * 100.0,
        "recall": recall_score(labels_all, preds_all, zero_division=0) * 100.0,
        "f1": f1_score(labels_all, preds_all, zero_division=0) * 100.0,
    }


def train_one_split(
    train_paths: Sequence[Path],
    train_labels: Sequence[int],
    eval_paths: Sequence[Path],
    eval_labels: Sequence[int],
    width: int,
    height: int,
    sampling: str,
    epochs: int,
    device: torch.device,
    direct_eval: bool = False,
    test_paths: Optional[Sequence[Path]] = None,
    test_labels: Optional[Sequence[int]] = None,
    save_path: Optional[Path] = None,
) -> Dict[str, float]:
    phys_bs, accum_steps = batch_and_accum_for_resolution(width, height, effective_bs=8)
    train_ds = ViolenceClipDataset(train_paths, train_labels, width, height, sampling=sampling, is_train=True)
    eval_ds = ViolenceClipDataset(eval_paths, eval_labels, width, height, sampling=sampling, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=phys_bs, shuffle=True, num_workers=4, pin_memory=True)
    eval_loader = DataLoader(eval_ds, batch_size=phys_bs, shuffle=False, num_workers=4, pin_memory=True)

    model = build_x3d_s(num_classes=2, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_acc = -1.0
    best_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for step, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y) / accum_steps
            scaler.scale(loss).backward()
            if step % accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        scheduler.step()

        if not direct_eval:
            metrics = evaluate_model(model, eval_loader, device)
            is_better = (metrics["accuracy"] > best_acc) or (
                metrics["accuracy"] == best_acc and metrics["loss"] < best_loss
            )
            if is_better:
                best_acc = metrics["accuracy"]
                best_loss = metrics["loss"]
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    if direct_eval:
        final_metrics = evaluate_model(model, eval_loader, device)
        if save_path is not None:
            torch.save(model.state_dict(), save_path)
        return final_metrics

    assert best_state is not None
    model.load_state_dict(best_state)
    if save_path is not None:
        torch.save(best_state, save_path)

    if test_paths is not None and test_labels is not None:
        test_ds = ViolenceClipDataset(test_paths, test_labels, width, height, sampling=sampling, is_train=False)
        test_loader = DataLoader(test_ds, batch_size=phys_bs, shuffle=False, num_workers=4, pin_memory=True)
        return evaluate_model(model, test_loader, device)
    return evaluate_model(model, eval_loader, device)


def load_source_groups(paths: Sequence[Path], source_csv: Optional[Path]) -> Optional[List[str]]:
    if source_csv is None:
        return None
    mapping: Dict[str, str] = {}
    with open(source_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mapping[row["filename"]] = row["group"]
    return [mapping.get(p.name, p.stem) for p in paths]


def cmd_train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Official RWF-2000 split layout: data_dir/train and data_dir/val
    if (data_dir / "train").is_dir() and (data_dir / "val").is_dir():
        tr_paths, tr_labels = discover_videos(data_dir / "train")
        va_paths, va_labels = discover_videos(data_dir / "val")
        if args.protocol == "70_10_20":
            # Split the 80% training set into 70% train / 10% val (7/8 vs 1/8)
            tr_p, val_p, tr_y, val_y = train_test_split(
                tr_paths, tr_labels, test_size=0.125, stratify=tr_labels, random_state=args.seed
            )
            metrics = train_one_split(
                tr_p, tr_y, val_p, val_y,
                args.width, args.height, args.sampling, args.epochs, device,
                direct_eval=False, test_paths=va_paths, test_labels=va_labels,
                save_path=out_dir / f"x3ds_{args.width}x{args.height}_70_10_20.pt",
            )
        else:
            metrics = train_one_split(
                tr_paths, tr_labels, va_paths, va_labels,
                args.width, args.height, args.sampling, args.epochs, device,
                direct_eval=False,
                save_path=out_dir / f"x3ds_{args.width}x{args.height}_80_20.pt",
            )
        print(f"Results ({args.protocol}, {args.width}x{args.height}): {metrics}")
        return

    # 5-fold cross-validation layout (Hockey Fight, Crowd, SCFD, RLVS)
    paths, labels = discover_videos(data_dir)
    groups = load_source_groups(paths, Path(args.source_csv) if args.source_csv else None)
    if groups is not None:
        splitter = StratifiedGroupKFold(n_splits=5)
        splits = list(splitter.split(paths, labels, groups))
    else:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
        splits = list(splitter.split(paths, labels))

    fold_results: List[Dict[str, float]] = []
    for fold_idx, (tr_idx, ev_idx) in enumerate(splits, start=1):
        tr_p = [paths[i] for i in tr_idx]
        tr_y = [labels[i] for i in tr_idx]
        ev_p = [paths[i] for i in ev_idx]
        ev_y = [labels[i] for i in ev_idx]

        if args.protocol == "70_10_20":
            sub_tr_p, sub_va_p, sub_tr_y, sub_va_y = train_test_split(
                tr_p, tr_y, test_size=0.125, stratify=tr_y, random_state=args.seed + fold_idx
            )
            res = train_one_split(
                sub_tr_p, sub_tr_y, sub_va_p, sub_va_y,
                args.width, args.height, args.sampling, args.epochs, device,
                direct_eval=False, test_paths=ev_p, test_labels=ev_y,
                save_path=out_dir / f"fold{fold_idx}_70_10_20.pt",
            )
        else:
            res = train_one_split(
                tr_p, tr_y, ev_p, ev_y,
                args.width, args.height, args.sampling, args.epochs, device,
                direct_eval=(args.protocol == "direct"),
                save_path=out_dir / f"fold{fold_idx}_{args.protocol}.pt",
            )
        fold_results.append(res)
        print(f"Fold {fold_idx}: Acc={res['accuracy']:.2f}% P={res['precision']:.2f}% R={res['recall']:.2f}% F1={res['f1']:.2f}%")

    for key in ["accuracy", "precision", "recall", "f1"]:
        vals = [r[key] for r in fold_results]
        print(f"Mean {key.capitalize():9s}: {np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f}%")


# ---------------------------------------------------------------------------
# Stage 3: End-to-End Latency Benchmark (CPU vs. NVIDIA NVDEC)
# ---------------------------------------------------------------------------
def decode_video_nvdec(path: Path, width: int, height: int, sampling: str, device: torch.device) -> torch.Tensor:
    import decord
    from decord import VideoReader, gpu

    decord.bridge.set_bridge("torch")
    vr = VideoReader(str(path), ctx=gpu(0))
    idxs = sample_indices(len(vr), sampling, is_train=False)
    batch = vr.get_batch(idxs).float() / 255.0  # (T, H, W, C) on GPU
    batch = batch.permute(0, 3, 1, 2)  # (T, C, H, W)
    batch = F.interpolate(batch, size=(height, width), mode="bilinear", align_corners=False)
    batch = (batch - KINETICS_MEAN) / KINETICS_STD
    return batch.permute(1, 0, 2, 3).unsqueeze(0).to(device)  # (1, C, T, H, W)


@torch.no_grad()
def cmd_benchmark(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths, _ = discover_videos(Path(args.data_dir))
    if args.max_clips > 0:
        paths = paths[: args.max_clips]

    model = build_x3d_s(num_classes=2, pretrained=False).to(device).eval()
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    resolutions = [(args.width, args.height)] if (args.width and args.height) else RWF_RESOLUTIONS
    print(f"Benchmarking {len(paths)} clips on {device} (backend={args.backend}, FP16, batch_size=1)")
    print(f"{'Resolution':<12} | {'Mean (ms)':>10} | {'p95 (ms)':>10}")
    print("-" * 38)

    for w, h in resolutions:
        # Warm-up
        dummy = torch.randn(1, 3, NUM_FRAMES, h, w, device=device)
        for _ in range(5):
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()

        times_ms: List[float] = []
        for p in paths:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if args.backend == "nvdec":
                x = decode_video_nvdec(p, w, h, args.sampling, device)
            else:
                x = decode_video_cpu(p, w, h, args.sampling, is_train=False).unsqueeze(0).to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        print(f"{w}x{h:<7} | {np.mean(times_ms):10.2f} | {np.percentile(times_ms, 95):10.2f}")


# ---------------------------------------------------------------------------
# Stage 4: Single-Clip Inference Demo
# ---------------------------------------------------------------------------
@torch.no_grad()
def cmd_infer(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_x3d_s(num_classes=2, pretrained=False).to(device).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    t0 = time.perf_counter()
    x = decode_video_cpu(Path(args.video), args.width, args.height, args.sampling, is_train=False).unsqueeze(0).to(device)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        probs = torch.softmax(model(x), dim=1)[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    pred_idx = int(probs.argmax().item())
    label = "Violence" if pred_idx == 1 else "Non-Violence"
    print(f"Video      : {args.video}")
    print(f"Prediction : {label} (confidence={probs[pred_idx].item() * 100:.2f}%)")
    print(f"Latency    : {elapsed_ms:.2f} ms ({args.width}x{args.height}, {device})")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dataset-Informed X3D-S Violence Detection Workflow")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ana = sub.add_parser("analyze", help="Compute dataset spatial stats & two-case resolution heuristic")
    p_ana.add_argument("--data-dir", required=True, help="Root folder containing Fight/NonFight subfolders")
    p_ana.set_defaults(func=cmd_analyze)

    p_tr = sub.add_parser("train", help="Train and evaluate RGB-only X3D-S")
    p_tr.add_argument("--data-dir", required=True)
    p_tr.add_argument("--width", type=int, default=480)
    p_tr.add_argument("--height", type=int, default=320)
    p_tr.add_argument("--sampling", choices=["uniform", "stride11"], default="stride11")
    p_tr.add_argument("--protocol", choices=["80_20", "70_10_20", "direct"], default="80_20")
    p_tr.add_argument("--source-csv", default=None, help="Optional CSV (filename,group) for source-aware splits")
    p_tr.add_argument("--epochs", type=int, default=10)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--output-dir", default="checkpoints")
    p_tr.set_defaults(func=cmd_train)

    p_bm = sub.add_parser("benchmark", help="Benchmark CPU vs. NVDEC end-to-end clip latency")
    p_bm.add_argument("--data-dir", required=True)
    p_bm.add_argument("--backend", choices=["cpu", "nvdec"], default="cpu")
    p_bm.add_argument("--sampling", choices=["uniform", "stride11"], default="stride11")
    p_bm.add_argument("--width", type=int, default=0, help="Leave 0 to sweep all 6 RWF-2000 resolutions")
    p_bm.add_argument("--height", type=int, default=0)
    p_bm.add_argument("--checkpoint", default=None)
    p_bm.add_argument("--max-clips", type=int, default=0, help="0 = evaluate all clips in data-dir")
    p_bm.set_defaults(func=cmd_benchmark)

    p_inf = sub.add_parser("infer", help="Run single-clip inference demo")
    p_inf.add_argument("--video", required=True)
    p_inf.add_argument("--checkpoint", required=True)
    p_inf.add_argument("--width", type=int, default=480)
    p_inf.add_argument("--height", type=int, default=320)
    p_inf.add_argument("--sampling", choices=["uniform", "stride11"], default="stride11")
    p_inf.set_defaults(func=cmd_infer)

    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
