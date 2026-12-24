#!/usr/bin/env python3
"""
End-to-End RGB-Only Violence Detection Workflow (X3D-S) with
Automatic Dataset-Informed Spatial Resolution Selection.

Default complete workflow (auto-selects resolution, trains, evaluates, benchmarks):
    python violence_pipeline.py run --data-dir datasets/RWF-2000

Optional manual resolution override:
    python violence_pipeline.py run --data-dir datasets/RWF-2000 --width 320 --height 240
"""

import argparse
import csv
import math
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

VIDEO_EXTS = {".avi", ".mp4", ".mkv", ".mov", ".mpg", ".mpeg"}
STANDARD_RATIOS: List[Tuple[int, int]] = [
    (1, 1),
    (5, 4),
    (4, 3),
    (3, 2),
    (16, 10),
    (16, 9),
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
# Dataset Discovery & Automatic Two-Case Resolution Heuristic
# ---------------------------------------------------------------------------
def discover_videos(data_dir: Path) -> Tuple[List[Path], List[int]]:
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


def collect_all_videos(data_dir: Path) -> List[Path]:
    if (data_dir / "train").is_dir() and (data_dir / "val").is_dir():
        tr_p, _ = discover_videos(data_dir / "train")
        va_p, _ = discover_videos(data_dir / "val")
        return tr_p + va_p
    paths, _ = discover_videos(data_dir)
    return paths


def reduced_ratio(w: int, h: int) -> Tuple[int, int]:
    g = math.gcd(w, h)
    return w // g, h // g


def analyze_dataset_spatial(paths: Sequence[Path]) -> Dict[str, object]:
    dims: List[Tuple[int, int]] = []
    frame_counts: List[int] = []
    for p in paths:
        cap = cv2.VideoCapture(str(p))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if w > 0 and h > 0:
            dims.append((w, h))
            if n_frames > 0:
                frame_counts.append(n_frames)

    n = len(dims)
    ratio_groups: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
    for w, h in dims:
        ratio_groups[reduced_ratio(w, h)].append((w, h))

    top_ratio, top_dims = max(ratio_groups.items(), key=lambda kv: len(kv[1]))
    top_share = len(top_dims) / n
    w_m = float(np.median([w for w, _ in dims]))
    h_m = float(np.median([h for _, h in dims]))
    mean_frames = float(np.mean(frame_counts)) if frame_counts else 0.0

    # Auto sampling: fixed stride-11 if clips are ~150 frames, else uniform
    auto_sampling = "stride11" if (len(frame_counts) > 0 and min(frame_counts) >= 145 and abs(mean_frames - 150.0) <= 5.0) else "uniform"

    if top_share > 0.50:
        counts = Counter(top_dims)
        max_freq = max(counts.values())
        candidates = [wh for wh, c in counts.items() if c == max_freq]
        w_s, h_s = min(candidates, key=lambda wh: wh[0] * wh[1])
        return {
            "count": n,
            "case": 1,
            "majority_ratio": f"{top_ratio[0]}:{top_ratio[1]}",
            "majority_share_pct": round(top_share * 100, 2),
            "median_wh": (w_m, h_m),
            "mean_frames": mean_frames,
            "auto_sampling": auto_sampling,
            "selected_wh": (w_s, h_s),
        }

    r_m = w_m / h_m
    a, b = min(STANDARD_RATIOS, key=lambda ab: abs((ab[0] / ab[1]) - r_m))
    k = max(1, math.floor(min(w_m / (32 * a), h_m / (32 * b))))
    w_s, h_s = 32 * a * k, 32 * b * k
    return {
        "count": n,
        "case": 2,
        "majority_ratio": f"{top_ratio[0]}:{top_ratio[1]}",
        "majority_share_pct": round(top_share * 100, 2),
        "median_wh": (w_m, h_m),
        "nearest_std_ratio": f"{a}:{b}",
        "k": k,
        "mean_frames": mean_frames,
        "auto_sampling": auto_sampling,
        "selected_wh": (w_s, h_s),
    }


def resolve_config(
    data_dir: Path,
    width: Optional[int],
    height: Optional[int],
    sampling: str,
) -> Tuple[int, int, str]:
    need_res = (width is None or height is None or width <= 0 or height <= 0)
    need_samp = (sampling == "auto")
    if not need_res and not need_samp:
        return int(width), int(height), sampling

    paths = collect_all_videos(data_dir)
    info = analyze_dataset_spatial(paths)
    w_s, h_s = info["selected_wh"]
    final_w = w_s if need_res else int(width)
    final_h = h_s if need_res else int(height)
    final_sampling = str(info["auto_sampling"]) if need_samp else sampling

    print(
        f"[Dataset-Informed] Scanned {info['count']} clips | "
        f"Case {info['case']} (top ratio {info['majority_ratio']} @ {info['majority_share_pct']}%, "
        f"median {info['median_wh'][0]:.0f}x{info['median_wh'][1]:.0f}) -> "
        f"using {final_w}x{final_h}, sampling={final_sampling}"
    )
    return final_w, final_h, final_sampling


# ---------------------------------------------------------------------------
# Frame Sampling & Dataset
# ---------------------------------------------------------------------------
def sample_indices(num_total_frames: int, sampling: str, is_train: bool) -> np.ndarray:
    if num_total_frames <= 0:
        return np.zeros(NUM_FRAMES, dtype=int)
    if sampling == "stride11":
        max_start = max(0, num_total_frames - 1 - 11 * (NUM_FRAMES - 1))
        s = random.randint(0, max_start) if (is_train and max_start > 0) else min(8, max_start)
        return np.array([min(s + 11 * i, num_total_frames - 1) for i in range(NUM_FRAMES)], dtype=int)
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

    processed = [
        cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (width, height), interpolation=cv2.INTER_LINEAR)
        for fr in selected
    ]
    arr = np.stack(processed, axis=0).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(3, 0, 1, 2)  # (C, T, H, W)
    if is_train and random.random() < 0.5:
        tensor = torch.flip(tensor, dims=[3])
    return (tensor - KINETICS_MEAN) / KINETICS_STD


def decode_video_nvdec(path: Path, width: int, height: int, sampling: str, device: torch.device) -> torch.Tensor:
    import decord
    from decord import VideoReader, gpu

    decord.bridge.set_bridge("torch")
    vr = VideoReader(str(path), ctx=gpu(0))
    idxs = sample_indices(len(vr), sampling, is_train=False)
    batch = vr.get_batch(idxs).float() / 255.0
    batch = batch.permute(0, 3, 1, 2)
    batch = F.interpolate(batch, size=(height, width), mode="bilinear", align_corners=False)
    batch = (batch - KINETICS_MEAN) / KINETICS_STD
    return batch.permute(1, 0, 2, 3).unsqueeze(0).to(device)


class ViolenceClipDataset(Dataset):
    def __init__(self, paths: Sequence[Path], labels: Sequence[int], width: int, height: int, sampling: str, is_train: bool) -> None:
        self.paths = list(paths)
        self.labels = list(labels)
        self.width = width
        self.height = height
        self.sampling = sampling
        self.is_train = is_train

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return decode_video_cpu(self.paths[idx], self.width, self.height, self.sampling, self.is_train), self.labels[idx]


# ---------------------------------------------------------------------------
# Model, Training, Evaluation & Benchmarking
# ---------------------------------------------------------------------------
def build_x3d_s(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    model = torch.hub.load("facebookresearch/pytorchvideo", "x3d_s", pretrained=pretrained)
    in_features = model.blocks[-1].proj.in_features
    model.blocks[-1].proj = nn.Linear(in_features, num_classes)
    return model


def batch_and_accum_for_resolution(width: int, height: int, effective_bs: int = 8) -> Tuple[int, int]:
    pixels = width * height
    if pixels >= 1280 * 720:
        return 2, max(1, effective_bs // 2)
    if pixels >= 480 * 320:
        return 4, max(1, effective_bs // 4)
    return effective_bs, 1


def save_checkpoint(path: Path, state_dict: Dict[str, torch.Tensor], width: int, height: int, sampling: str) -> None:
    torch.save({"state_dict": state_dict, "width": width, "height": height, "sampling": sampling}, path)


def load_checkpoint(path: Path, device: torch.device) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"], ckpt
    return ckpt, {}


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    preds_all: List[int] = []
    labels_all: List[int] = []
    total_loss, total_n = 0.0, 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(x)
            loss = criterion(logits, y)
        preds_all.extend(logits.argmax(dim=1).cpu().tolist())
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
    train_loader = DataLoader(
        ViolenceClipDataset(train_paths, train_labels, width, height, sampling, is_train=True),
        batch_size=phys_bs, shuffle=True, num_workers=4, pin_memory=True,
    )
    eval_loader = DataLoader(
        ViolenceClipDataset(eval_paths, eval_labels, width, height, sampling, is_train=False),
        batch_size=phys_bs, shuffle=False, num_workers=4, pin_memory=True,
    )

    model = build_x3d_s(num_classes=2, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_acc, best_loss, best_state = -1.0, float("inf"), None
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for step, (x, y) in enumerate(train_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                loss = criterion(model(x), y) / accum_steps
            scaler.scale(loss).backward()
            if step % accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        scheduler.step()

        if not direct_eval:
            m = evaluate_model(model, eval_loader, device)
            if (m["accuracy"] > best_acc) or (m["accuracy"] == best_acc and m["loss"] < best_loss):
                best_acc, best_loss = m["accuracy"], m["loss"]
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    if direct_eval:
        if save_path is not None:
            save_checkpoint(save_path, {k: v.cpu() for k, v in model.state_dict().items()}, width, height, sampling)
        return evaluate_model(model, eval_loader, device)

    assert best_state is not None
    model.load_state_dict(best_state)
    if save_path is not None:
        save_checkpoint(save_path, best_state, width, height, sampling)

    if test_paths is not None and test_labels is not None:
        test_loader = DataLoader(
            ViolenceClipDataset(test_paths, test_labels, width, height, sampling, is_train=False),
            batch_size=phys_bs, shuffle=False, num_workers=4, pin_memory=True,
        )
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


@torch.no_grad()
def run_benchmark(
    paths: Sequence[Path],
    width: int,
    height: int,
    sampling: str,
    backend: str,
    device: torch.device,
    checkpoint: Optional[Path] = None,
) -> Tuple[float, float]:
    model = build_x3d_s(num_classes=2, pretrained=False).to(device).eval()
    if checkpoint is not None and checkpoint.is_file():
        state_dict, _ = load_checkpoint(checkpoint, device)
        model.load_state_dict(state_dict)

    dummy = torch.randn(1, 3, NUM_FRAMES, height, width, device=device)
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
        if backend == "nvdec":
            x = decode_video_nvdec(p, width, height, sampling, device)
        else:
            x = decode_video_cpu(p, width, height, sampling, is_train=False).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return float(np.mean(times_ms)), float(np.percentile(times_ms, 95))


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------
def cmd_analyze(args: argparse.Namespace) -> None:
    paths = collect_all_videos(Path(args.data_dir))
    info = analyze_dataset_spatial(paths)
    w_s, h_s = info["selected_wh"]
    print(f"Videos            : {info['count']}")
    print(f"Mean frames       : {info['mean_frames']:.2f} (auto sampling: {info['auto_sampling']})")
    print(f"Top aspect ratio  : {info['majority_ratio']} ({info['majority_share_pct']:.2f}%)")
    print(f"Median (W, H)     : {info['median_wh'][0]:.1f} x {info['median_wh'][1]:.1f}")
    print(f"Selected input    : {w_s} x {h_s} (Case {info['case']})")


def execute_training(args: argparse.Namespace) -> Tuple[int, int, str, Optional[Path], List[Path]]:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    width, height, sampling = resolve_config(data_dir, args.width, args.height, args.sampling)

    if (data_dir / "train").is_dir() and (data_dir / "val").is_dir():
        tr_paths, tr_labels = discover_videos(data_dir / "train")
        va_paths, va_labels = discover_videos(data_dir / "val")
        ckpt_path = out_dir / f"x3ds_{width}x{height}_{args.protocol}.pt"
        if args.protocol == "70_10_20":
            tr_p, val_p, tr_y, val_y = train_test_split(
                tr_paths, tr_labels, test_size=0.125, stratify=tr_labels, random_state=args.seed
            )
            metrics = train_one_split(
                tr_p, tr_y, val_p, val_y, width, height, sampling, args.epochs, device,
                direct_eval=False, test_paths=va_paths, test_labels=va_labels, save_path=ckpt_path,
            )
        else:
            metrics = train_one_split(
                tr_paths, tr_labels, va_paths, va_labels, width, height, sampling, args.epochs, device,
                direct_eval=False, save_path=ckpt_path,
            )
        print(
            f"[Results] {args.protocol} @ {width}x{height}: "
            f"Acc={metrics['accuracy']:.2f}% P={metrics['precision']:.2f}% "
            f"R={metrics['recall']:.2f}% F1={metrics['f1']:.2f}%"
        )
        return width, height, sampling, ckpt_path, va_paths

    paths, labels = discover_videos(data_dir)
    groups = load_source_groups(paths, Path(args.source_csv) if args.source_csv else None)
    if groups is not None:
        splits = list(StratifiedGroupKFold(n_splits=5).split(paths, labels, groups))
    else:
        splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed).split(paths, labels))

    fold_results: List[Dict[str, float]] = []
    last_ckpt: Optional[Path] = None
    last_eval_paths: List[Path] = []
    for fold_idx, (tr_idx, ev_idx) in enumerate(splits, start=1):
        tr_p, tr_y = [paths[i] for i in tr_idx], [labels[i] for i in tr_idx]
        ev_p, ev_y = [paths[i] for i in ev_idx], [labels[i] for i in ev_idx]
        last_ckpt = out_dir / f"fold{fold_idx}_{width}x{height}_{args.protocol}.pt"
        last_eval_paths = ev_p

        if args.protocol == "70_10_20":
            sub_tr_p, sub_va_p, sub_tr_y, sub_va_y = train_test_split(
                tr_p, tr_y, test_size=0.125, stratify=tr_y, random_state=args.seed + fold_idx
            )
            res = train_one_split(
                sub_tr_p, sub_tr_y, sub_va_p, sub_va_y, width, height, sampling, args.epochs, device,
                direct_eval=False, test_paths=ev_p, test_labels=ev_y, save_path=last_ckpt,
            )
        else:
            res = train_one_split(
                tr_p, tr_y, ev_p, ev_y, width, height, sampling, args.epochs, device,
                direct_eval=(args.protocol == "direct"), save_path=last_ckpt,
            )
        fold_results.append(res)
        print(f"Fold {fold_idx}: Acc={res['accuracy']:.2f}% P={res['precision']:.2f}% R={res['recall']:.2f}% F1={res['f1']:.2f}%")

    for key in ["accuracy", "precision", "recall", "f1"]:
        vals = [r[key] for r in fold_results]
        print(f"Mean {key.capitalize():9s}: {np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f}%")
    return width, height, sampling, last_ckpt, last_eval_paths


def cmd_run(args: argparse.Namespace) -> None:
    """Complete workflow: auto-select resolution -> train & evaluate -> benchmark latency."""
    width, height, sampling, ckpt_path, eval_paths = execute_training(args)
    if not args.skip_benchmark and eval_paths:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sample_paths = eval_paths[: args.max_bench_clips] if args.max_bench_clips > 0 else eval_paths
        mean_ms, p95_ms = run_benchmark(sample_paths, width, height, sampling, args.backend, device, ckpt_path)
        print(f"[Latency] {width}x{height} ({args.backend}, FP16, BS=1): mean={mean_ms:.2f} ms | p95={p95_ms:.2f} ms")


def cmd_train(args: argparse.Namespace) -> None:
    execute_training(args)


def cmd_benchmark(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    width, height, sampling = resolve_config(data_dir, args.width, args.height, args.sampling)
    paths = collect_all_videos(data_dir)
    if args.max_clips > 0:
        paths = paths[: args.max_clips]
    mean_ms, p95_ms = run_benchmark(
        paths, width, height, sampling, args.backend, device,
        Path(args.checkpoint) if args.checkpoint else None,
    )
    print(f"[Latency] {width}x{height} ({args.backend}, FP16, BS=1, n={len(paths)}): mean={mean_ms:.2f} ms | p95={p95_ms:.2f} ms")


@torch.no_grad()
def cmd_infer(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict, meta = load_checkpoint(Path(args.checkpoint), device)
    width = args.width or int(meta.get("width", 480))
    height = args.height or int(meta.get("height", 320))
    sampling = args.sampling if args.sampling != "auto" else str(meta.get("sampling", "stride11"))

    model = build_x3d_s(num_classes=2, pretrained=False).to(device).eval()
    model.load_state_dict(state_dict)

    t0 = time.perf_counter()
    x = decode_video_cpu(Path(args.video), width, height, sampling, is_train=False).unsqueeze(0).to(device)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        probs = torch.softmax(model(x), dim=1)[0]
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    pred_idx = int(probs.argmax().item())
    label = "Violence" if pred_idx == 1 else "Non-Violence"
    print(f"Video      : {args.video}")
    print(f"Prediction : {label} ({probs[pred_idx].item() * 100:.2f}%)")
    print(f"Config     : {width}x{height}, {sampling} | {elapsed_ms:.2f} ms ({device})")


def add_common_train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data-dir", required=True, help="Dataset folder (Fight/NonFight or train/val)")
    p.add_argument("--width", type=int, default=None, help="Optional manual width override (default: auto)")
    p.add_argument("--height", type=int, default=None, help="Optional manual height override (default: auto)")
    p.add_argument("--sampling", choices=["auto", "uniform", "stride11"], default="auto")
    p.add_argument("--protocol", choices=["80_20", "70_10_20", "direct"], default="80_20")
    p.add_argument("--source-csv", default=None, help="Optional CSV (filename,group) for source-aware splits")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="checkpoints")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dataset-Informed X3D-S Violence Detection Workflow")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Complete workflow: auto resolution -> train/eval -> latency benchmark")
    add_common_train_args(p_run)
    p_run.add_argument("--backend", choices=["cpu", "nvdec"], default="cpu")
    p_run.add_argument("--skip-benchmark", action="store_true")
    p_run.add_argument("--max-bench-clips", type=int, default=0)
    p_run.set_defaults(func=cmd_run)

    p_ana = sub.add_parser("analyze", help="Inspect dataset spatial stats and selected resolution")
    p_ana.add_argument("--data-dir", required=True)
    p_ana.set_defaults(func=cmd_analyze)

    p_tr = sub.add_parser("train", help="Train and evaluate RGB-only X3D-S (auto or manual resolution)")
    add_common_train_args(p_tr)
    p_tr.set_defaults(func=cmd_train)

    p_bm = sub.add_parser("benchmark", help="Measure end-to-end clip latency (CPU or NVDEC)")
    p_bm.add_argument("--data-dir", required=True)
    p_bm.add_argument("--width", type=int, default=None)
    p_bm.add_argument("--height", type=int, default=None)
    p_bm.add_argument("--sampling", choices=["auto", "uniform", "stride11"], default="auto")
    p_bm.add_argument("--backend", choices=["cpu", "nvdec"], default="cpu")
    p_bm.add_argument("--checkpoint", default=None)
    p_bm.add_argument("--max-clips", type=int, default=0)
    p_bm.set_defaults(func=cmd_benchmark)

    p_inf = sub.add_parser("infer", help="Run single-clip inference (auto-loads resolution from checkpoint)")
    p_inf.add_argument("--video", required=True)
    p_inf.add_argument("--checkpoint", required=True)
    p_inf.add_argument("--width", type=int, default=None)
    p_inf.add_argument("--height", type=int, default=None)
    p_inf.add_argument("--sampling", choices=["auto", "uniform", "stride11"], default="auto")
    p_inf.set_defaults(func=cmd_infer)

    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    args.func(args)
