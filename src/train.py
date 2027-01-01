"""Shared outer BF16 AdamW cosine trainer for the Q1 violence detection benchmark.

Strictly enforces:
- Rotating 60/20/20 grouped 5-fold CV (or Official 80/20 comparison mode).
- Single-pass deterministic eval (1 clip x 1 full-frame crop; NO 30-view multi-crop).
- Mild full-scene augmentations only (NO RandomResizedCrop).
- Zero test-set peeking: checkpoint selection on Val Macro-F1 (tie-break Val CE loss),
  patience 7, saturation guard (Val Macro-F1 >= 0.9999 & losses < 1e-3 for 2 epochs).
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from .audit.common import write_json
from .data.dataset import VideoClipDataset, read_split_csv
from .data.transforms import FullFrameVideoTransform
from .ethics import load_dataset_config
from .metrics import compute_binary_metrics
from .models.factory import build_model, build_param_groups

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAINING_CFG_PATH = REPO_ROOT / "configs" / "training.yaml"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def partition_rows(
    rows: list[dict[str, Any]], fold: int, split_mode: str = "grouped"
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (train, val, test) for rotating 60/20/20 CV or official 80/20 mode."""
    if split_mode == "grouped":
        if not (0 <= fold < 5):
            raise ValueError(f"grouped fold must be 0..4, got {fold}")
        test_fold = fold
        val_fold = (fold + 1) % 5
        test_rows = [r for r in rows if r["fold"] == test_fold]
        val_rows = [r for r in rows if r["fold"] == val_fold]
        train_rows = [r for r in rows if r["fold"] not in (test_fold, val_fold)]
    elif split_mode == "official":
        if not (0 <= fold < 4):
            raise ValueError(f"official validation rotation must be 0..3, got {fold}")
        # Official test is always fold 0; official train folds are 1..4.
        val_fold = fold + 1
        test_rows = [r for r in rows if r["fold"] == 0]
        val_rows = [r for r in rows if r["fold"] == val_fold]
        train_rows = [r for r in rows if r["fold"] not in (0, val_fold)]
    else:
        raise ValueError(f"Unsupported split_mode: {split_mode}")
    return train_rows, val_rows, test_rows


class Static1FDataset(VideoClipDataset):
    """Static single-frame shortcut diagnostic: repeats the middle frame T times."""

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        x, label, vid = super().__getitem__(idx)
        mid = x.size(1) // 2
        x_static = x[:, mid : mid + 1].expand_as(x).contiguous()
        return x_static, label, vid


def _lr_lambda(epoch: int, total_epochs: int, warmup_epochs: int, min_ratio: float) -> float:
    if epoch < warmup_epochs:
        return float(epoch + 1) / float(max(1, warmup_epochs))
    progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return min_ratio + (1.0 - min_ratio) * cosine


def _write_oof_csv(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["video_id", "label", "cluster_id", "logit0", "logit1", "prob"]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(records)


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
    cluster_map: dict[str, str],
    max_batches: int | None = None,
) -> tuple[dict[str, float], float, list[dict[str, Any]]]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    records: list[dict[str, Any]] = []
    for b_idx, (x, y, vids) in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=use_bf16 and device.type == "cuda",
        ):
            logits = model(x)
            loss = F.cross_entropy(logits.float(), y, reduction="sum")
        total_loss += float(loss.item())
        total_n += int(y.size(0))
        probs = logits.float().softmax(dim=1)[:, 1].cpu().tolist()
        l_cpu = logits.float().cpu().tolist()
        for vid, lbl, lg, pr in zip(vids, y.cpu().tolist(), l_cpu, probs):
            records.append(
                {
                    "video_id": vid,
                    "label": int(lbl),
                    "cluster_id": cluster_map.get(vid, vid),
                    "logit0": round(float(lg[0]), 6),
                    "logit1": round(float(lg[1]), 6),
                    "prob": round(float(pr), 6),
                }
            )
    avg_loss = total_loss / max(1, total_n)
    metrics = compute_binary_metrics(
        [r["label"] for r in records], [r["prob"] for r in records], threshold=0.5
    )
    return metrics, avg_loss, records


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    train_cfg = yaml.safe_load(TRAINING_CFG_PATH.read_text(encoding="utf-8"))
    ds_cfg = load_dataset_config(args.dataset)
    split_csv = (
        ds_cfg["official_split_csv"] if args.split_mode == "official" else ds_cfg["split_csv"]
    )
    if not split_csv:
        raise ValueError(f"Dataset '{args.dataset}' has no {args.split_mode} split CSV.")
    split_path = REPO_ROOT / split_csv
    if not split_path.exists():
        raise FileNotFoundError(
            f"Split CSV not frozen yet: {split_path}. Run calibrate + splitter first."
        )

    rows = read_split_csv(split_path)
    cluster_map = {r["video_id"]: r["cluster_id"] for r in rows}
    train_rows, val_rows, test_rows = partition_rows(rows, args.fold, args.split_mode)
    if args.smoke:
        train_rows = train_rows[: max(2, args.batch_size * 2)]
        val_rows = val_rows[: max(2, args.batch_size * 2)]
        test_rows = test_rows[: max(2, args.batch_size * 2)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model, m_cfg = build_model(
        args.model,
        pretrained=not args.no_pretrained,
        num_classes=int(train_cfg["num_classes"]),
        input_size=args.input_size,
    )
    model.to(device)

    input_size = int(m_cfg["input_size"])
    num_frames = int(m_cfg["num_frames"])
    mean = tuple(m_cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(m_cfg.get("std", (0.229, 0.224, 0.225)))
    aug = train_cfg["augmentation"]
    cj = aug["color_jitter"]

    tf_train = FullFrameVideoTransform(
        size=input_size,
        mean=mean,
        std=std,
        train=True,
        horizontal_flip_p=float(aug["horizontal_flip_p"]),
        color_jitter=(float(cj["brightness"]), float(cj["contrast"]), float(cj["saturation"])),
    )
    tf_eval = FullFrameVideoTransform(size=input_size, mean=mean, std=std, train=False)

    ds_cls = Static1FDataset if args.static_1f else VideoClipDataset
    decoded_cache_dir = (
        None
        if str(args.decoded_cache).strip().lower() in ("", "none")
        else args.decoded_cache
    )
    tr_ds = ds_cls(
        train_rows,
        num_frames=num_frames,
        transform=tf_train,
        decoder=args.decoder,
        dataset=args.dataset,
        decoded_cache_dir=decoded_cache_dir,
    )
    va_ds = ds_cls(
        val_rows,
        num_frames=num_frames,
        transform=tf_eval,
        decoder=args.decoder,
        dataset=args.dataset,
        decoded_cache_dir=decoded_cache_dir,
    )
    te_ds = ds_cls(
        test_rows,
        num_frames=num_frames,
        transform=tf_eval,
        decoder=args.decoder,
        dataset=args.dataset,
        decoded_cache_dir=decoded_cache_dir,
    )

    loader_kwargs: dict[str, Any] = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    tr_loader = DataLoader(tr_ds, shuffle=True, **loader_kwargs)
    va_loader = DataLoader(va_ds, shuffle=False, **loader_kwargs)
    te_loader = DataLoader(te_ds, shuffle=False, **loader_kwargs)

    eff_bs = int(train_cfg["batching"]["effective_batch_size"])
    grad_accum = max(1, math.ceil(eff_bs / args.batch_size))
    epochs = 1 if args.smoke else int(args.epochs or train_cfg["schedule"]["epochs"])
    warmup = 0 if args.smoke else int(train_cfg["schedule"]["warmup_epochs"])
    peak_lr = float(m_cfg["peak_lr"])
    eta_min = float(train_cfg["schedule"]["eta_min"])
    min_ratio = eta_min / max(1e-12, peak_lr)
    grad_clip = float(m_cfg.get("grad_clip", 1.0))

    param_groups = build_param_groups(
        model,
        peak_lr=peak_lr,
        weight_decay=float(m_cfg["weight_decay"]),
        layer_decay=float(m_cfg.get("layer_decay", 1.0)),
    )
    optimizer = torch.optim.AdamW(
        param_groups,
        betas=tuple(train_cfg["optimizer"]["betas"]),
        eps=float(train_cfg["optimizer"]["eps"]),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda ep: _lr_lambda(ep, epochs, warmup, min_ratio)
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_dir / "best.pt"
    last_ckpt = out_dir / "last.pt"

    patience = int(train_cfg["early_stopping"]["patience"])
    sat_cfg = train_cfg["early_stopping"]["saturation_guard"]
    best_key: tuple[float, float] = (-1.0, float("-inf"))
    best_epoch = -1
    no_improve = 0
    sat_streak = 0
    start_epoch = 0
    history: list[dict[str, Any]] = []

    if args.resume and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = int(ck["epoch"]) + 1
        best_key = tuple(ck["best_key"])
        best_epoch = int(ck["best_epoch"])
        no_improve = int(ck["no_improve"])
        history = list(ck["history"])

    t0 = time.perf_counter()
    max_b = 2 if args.smoke else None

    for epoch in range(start_epoch, epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        tr_loss_sum = 0.0
        tr_n = 0
        for step, (x, y, _) in enumerate(tr_loader):
            if max_b is not None and step >= max_b:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                logits = model(x)
                loss = F.cross_entropy(logits.float(), y)
            (loss / grad_accum).backward()
            tr_loss_sum += float(loss.item()) * int(y.size(0))
            tr_n += int(y.size(0))
            if (step + 1) % grad_accum == 0 or (step + 1) == len(tr_loader) or (
                max_b is not None and (step + 1) >= max_b
            ):
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        tr_loss = tr_loss_sum / max(1, tr_n)
        val_m, val_loss, val_recs = evaluate(
            model, va_loader, device, use_bf16, cluster_map, max_batches=max_b
        )
        cur_key = (float(val_m["macro_f1"]), -float(val_loss))
        improved = cur_key > best_key
        if improved:
            best_key = cur_key
            best_epoch = epoch
            no_improve = 0
            state_to_save = model.state_dict()
            if args.ckpt_dtype == "bf16" and use_bf16:
                state_to_save = {
                    k: (v.detach().to(torch.bfloat16) if v.is_floating_point() else v.detach())
                    for k, v in state_to_save.items()
                }
            torch.save({"model": state_to_save, "epoch": epoch, "val_metrics": val_m}, best_ckpt)
            _write_oof_csv(out_dir / "val_oof.csv", val_recs)
        else:
            no_improve += 1

        if (
            sat_cfg["enabled"]
            and val_m["macro_f1"] >= float(sat_cfg["val_macro_f1_gte"])
            and tr_loss < float(sat_cfg["loss_lt"])
            and val_loss < float(sat_cfg["loss_lt"])
        ):
            sat_streak += 1
        else:
            sat_streak = 0

        rec = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[-1]["lr"]),
            "train_loss": round(tr_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_macro_f1": round(float(val_m["macro_f1"]), 6),
            "val_accuracy": round(float(val_m["accuracy"]), 6),
            "improved": improved,
        }
        history.append(rec)
        print(
            f"[ep {epoch + 1:02d}/{epochs}] tr_loss={tr_loss:.4f} va_loss={val_loss:.4f} "
            f"va_f1={val_m['macro_f1']:.4f} {'*' if improved else ''}",
            flush=True,
        )
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "best_key": list(best_key),
                "best_epoch": best_epoch,
                "no_improve": no_improve,
                "history": history,
            },
            last_ckpt,
        )
        if not args.smoke and (no_improve >= patience or sat_streak >= int(sat_cfg["consecutive_epochs"])):
            print(f"[early-stop] epoch={epoch + 1} no_improve={no_improve} sat={sat_streak}", flush=True)
            break

    # Final single pass on held-out test fold using validation-selected best checkpoint.
    best_state = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(best_state["model"])
    test_m, test_loss, test_recs = evaluate(
        model, te_loader, device, use_bf16, cluster_map, max_batches=max_b
    )
    _write_oof_csv(out_dir / "test_oof.csv", test_recs)
    elapsed = round(time.perf_counter() - t0, 2)

    summary = {
        "dataset": args.dataset,
        "model": args.model,
        "fold": args.fold,
        "split_mode": args.split_mode,
        "input_size": input_size,
        "num_frames": num_frames,
        "seed": args.seed,
        "static_1f": bool(args.static_1f),
        "smoke": bool(args.smoke),
        "device": str(device),
        "bf16": use_bf16,
        "best_epoch": best_epoch,
        "elapsed_sec": elapsed,
        "n_params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "val_metrics": best_state["val_metrics"],
        "test_loss": round(test_loss, 6),
        "test_metrics": test_m,
    }
    write_json(out_dir / "history.json", history)
    write_json(out_dir / "summary.json", summary)
    # Remove bulky optimizer resume state on completion to protect SACF's 96 GB /home quota.
    last_ckpt.unlink(missing_ok=True)
    if args.drop_ckpt_after_eval:
        best_ckpt.unlink(missing_ok=True)
    print(
        f"[DONE] {args.model} on {args.dataset} fold={args.fold} ({args.split_mode}) | "
        f"test_f1={test_m['macro_f1']:.4f} auc={test_m['roc_auc']:.4f} ({elapsed}s)",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Q1 shared BF16 AdamW cosine trainer")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--split-mode", choices=("grouped", "official"), default="grouped")
    parser.add_argument("--input-size", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--static-1f", action="store_true")
    parser.add_argument("--decoder", choices=("pyav", "nvdec"), default="pyav")
    parser.add_argument(
        "--decoded-cache",
        default="data/decoded_cache",
        help="Path to pre-decoded uint8 .npy memmap cache ('' or 'none' to disable).",
    )
    parser.add_argument("--ckpt-dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument(
        "--drop-ckpt-after-eval",
        action="store_true",
        help="Delete best.pt after writing test_oof.csv and summary.json.",
    )
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
