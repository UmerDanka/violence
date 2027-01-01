"""7x7 cross-dataset zero-shot transfer evaluator with validation-calibrated thresholds.

Excludes verified cross-dataset overlaps listed in data/splits/cross_dataset_exclude.csv
and separates representation shift (ROC-AUC, PR-AUC) from threshold miscalibration
(default 0.5, Youden-J, and Fixed-Specificity Recall derived strictly on source val_oof.csv).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from .audit.common import MANIFESTS_DIR, REPO_ROOT, SPLITS_DIR, write_json
from .data.dataset import VideoClipDataset, read_split_csv
from .data.transforms import FullFrameVideoTransform
from .ethics import ALL_DATASETS, load_dataset_config
from .metrics import compute_binary_metrics, find_validation_thresholds
from .models.factory import build_model
from .train import evaluate


def load_exclusions(source: str, target: str, exclude_csv: Path | None = None) -> set[str]:
    excl_path = exclude_csv or (SPLITS_DIR / "cross_dataset_exclude.csv")
    if not excl_path.exists():
        return set()
    blocked: set[str] = set()
    with excl_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["source"] == source and r["target"] == target:
                blocked.add(r["video_id"])
    return blocked


def load_oof_arrays(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    ys, ps = [], []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            ys.append(int(r["label"]))
            ps.append(float(r["prob"]))
    return np.array(ys, dtype=int), np.array(ps, dtype=np.float64)


def run_zeroshot(
    model_name: str,
    source_dataset: str,
    runs_root: Path,
    targets: list[str] | None = None,
    folds: list[int] | None = None,
    batch_size: int = 8,
    num_workers: int = 2,
    input_size: int | None = None,
    decoded_cache: str | None = "data/decoded_cache",
    exclude_csv: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model, m_cfg = build_model(model_name, pretrained=False, input_size=input_size)
    model.to(device)

    size = int(m_cfg["input_size"])
    num_frames = int(m_cfg["num_frames"])
    tf = FullFrameVideoTransform(
        size=size,
        mean=tuple(m_cfg.get("mean", (0.485, 0.456, 0.406))),
        std=tuple(m_cfg.get("std", (0.229, 0.224, 0.225))),
        train=False,
    )

    source_cfg = load_dataset_config(source_dataset)
    source_setting = str(source_cfg.get("capture_setting", "unknown"))
    target_list = targets or [d for d in ALL_DATASETS if d != source_dataset]
    fold_list = folds or [0, 1, 2, 3, 4]
    results: dict[str, Any] = {
        "model": model_name,
        "source_dataset": source_dataset,
        "source_capture_setting": source_setting,
        "folds": fold_list,
        "targets": {},
    }

    for target in target_list:
        ds_cfg = load_dataset_config(target)
        target_setting = str(ds_cfg.get("capture_setting", "unknown"))
        transfer_regime = f"{source_setting}_to_{target_setting}"
        split_path = REPO_ROOT / ds_cfg["split_csv"]
        if not split_path.exists():
            results["targets"][target] = {
                "status": "split_not_frozen",
                "target_capture_setting": target_setting,
                "transfer_regime": transfer_regime,
            }
            continue
        excluded = load_exclusions(source_dataset, target, exclude_csv=exclude_csv)
        rows = [r for r in read_split_csv(split_path) if r["video_id"] not in excluded]
        cluster_map = {r["video_id"]: r["cluster_id"] for r in rows}
        decoded_cache_dir = (
            None
            if decoded_cache is None or str(decoded_cache).strip().lower() in ("", "none")
            else decoded_cache
        )
        loader_kwargs: dict[str, Any] = {
            "batch_size": batch_size,
            "shuffle": False,
            "num_workers": num_workers,
            "pin_memory": device.type == "cuda",
        }
        if num_workers > 0:
            loader_kwargs["persistent_workers"] = True
            loader_kwargs["prefetch_factor"] = 2
        loader = DataLoader(
            VideoClipDataset(
                rows,
                num_frames=num_frames,
                transform=tf,
                dataset=target,
                decoded_cache_dir=decoded_cache_dir,
            ),
            **loader_kwargs,
        )

        per_fold = []
        for k in fold_list:
            fold_dir = runs_root / model_name / source_dataset / f"fold_{k}"
            ckpt = fold_dir / "best.pt"
            val_oof = fold_dir / "val_oof.csv"
            if not ckpt.exists() or not val_oof.exists():
                continue
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            model.load_state_dict(state["model"])
            y_val, p_val = load_oof_arrays(val_oof)
            thrs = find_validation_thresholds(y_val, p_val)
            _, _, recs = evaluate(model, loader, device, use_bf16, cluster_map)
            yt = np.array([r["label"] for r in recs], dtype=int)
            pt = np.array([r["prob"] for r in recs], dtype=np.float64)
            fold_res = {
                "fold": k,
                "thresholds": thrs,
                "default_0.5": compute_binary_metrics(yt, pt, threshold=0.5),
                "youden_j": compute_binary_metrics(yt, pt, threshold=thrs["youden_j"]),
                "fixed_spec_95": compute_binary_metrics(
                    yt, pt, threshold=thrs.get("fixed_spec_95", 0.5)
                ),
            }
            per_fold.append(fold_res)

        if not per_fold:
            results["targets"][target] = {"status": "missing_checkpoints"}
            continue

        def _agg(op: str, key: str, items: list[dict[str, Any]] = per_fold) -> dict[str, float]:
            vals = [f[op][key] for f in items if not np.isnan(f[op][key])]
            return {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
            }

        results["targets"][target] = {
            "status": "ok",
            "target_capture_setting": target_setting,
            "transfer_regime": transfer_regime,
            "evaluated_clips": len(rows),
            "excluded_overlap_clips": len(excluded),
            "n_folds": len(per_fold),
            "roc_auc": _agg("default_0.5", "roc_auc"),
            "pr_auc": _agg("default_0.5", "pr_auc"),
            "default_0.5_accuracy": _agg("default_0.5", "accuracy"),
            "default_0.5_recall": _agg("default_0.5", "sensitivity"),
            "youden_j_macro_f1": _agg("youden_j", "macro_f1"),
            "fixed_spec_95_recall": _agg("fixed_spec_95", "sensitivity"),
            "per_fold": per_fold,
        }
        print(
            f"[ZS] {model_name}: {source_dataset} -> {target} | "
            f"AUC={results['targets'][target]['roc_auc']['mean']:.4f} "
            f"±{results['targets'][target]['roc_auc']['std']:.4f}",
            flush=True,
        )

    out = output_path or (MANIFESTS_DIR / f"zeroshot_{model_name}_{source_dataset}.json")
    write_json(out, results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-dataset zero-shot evaluation")
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--runs-root", default="results/runs")
    parser.add_argument("--targets", nargs="*", default=None)
    parser.add_argument("--folds", nargs="*", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--input-size", type=int, default=None)
    parser.add_argument(
        "--decoded-cache",
        default="data/decoded_cache",
        help="Path to pre-decoded uint8 .npy memmap cache ('' or 'none' to disable).",
    )
    parser.add_argument(
        "--exclude-csv",
        default=None,
        help="Optional overlap CSV (e.g. data/splits/cross_dataset_exclude_conservative.csv)",
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    run_zeroshot(
        model_name=args.model,
        source_dataset=args.source,
        runs_root=Path(args.runs_root),
        targets=args.targets,
        folds=args.folds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        input_size=args.input_size,
        decoded_cache=args.decoded_cache,
        exclude_csv=Path(args.exclude_csv) if args.exclude_csv else None,
        output_path=Path(args.output) if args.output else None,
    )


if __name__ == "__main__":
    main()
