"""Automated Tier-1 synthetic-duplicate recall benchmark for dedup calibration.

Strictly restricted to consented Tier-1 datasets (bus, airtlab, vid) via
`assert_tier1_visual_allowed`. Generates realistic duplicate distortions in a temporary
cache folder, evaluates against the 150 human-verified Tier-1 hard negatives, deletes
all temporary distorted videos, and writes data/manifests/dedup_recall_benchmark.json.
"""

from __future__ import annotations

import argparse
import random
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from src.ethics import assert_tier1_visual_allowed

from .common import (
    CACHE_DIR,
    DATA_DIR,
    MANIFESTS_DIR,
    read_json,
    resolve_preferred_video,
    write_json,
)
from .dedup import (
    DINO_MODEL_NAME,
    IMAGENET_MEAN,
    IMAGENET_STD,
    _aligned_dinov2_metrics,
    _dct_hash,
    _dhash,
    _load_dinov2,
    compute_dup_score,
    compute_temporal_deltas,
    decode_5_keyframes,
)

TMP_DIR = CACHE_DIR / "stress_tmp"
SAMPLE_PATH = CACHE_DIR / "calibration_sample.json"
LABELS_PATH = DATA_DIR / "calibration_labels.json"
OUT_PATH = MANIFESTS_DIR / "dedup_recall_benchmark.json"

DISTORTIONS = (
    "crf32_reencode",
    "downscale_05x",
    "trim_15pct",
    "brightness_shift",
    "combined_stress",
)


def _distort_clip(src: Path, dst: Path, kind: str, num_frames: int, fps: float) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", str(src)]
    if kind == "crf32_reencode":
        cmd += ["-c:v", "libx264", "-crf", "32", "-preset", "fast", "-pix_fmt", "yuv420p", "-an"]
    elif kind == "downscale_05x":
        cmd += [
            "-vf",
            "scale=trunc(iw/4)*2:trunc(ih/4)*2",
            "-c:v",
            "libx264",
            "-crf",
            "23",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-an",
        ]
    elif kind == "trim_15pct":
        dur = max(0.2, num_frames / max(1.0, fps))
        skip_s = round(dur * 0.15, 3)
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            str(skip_s),
            "-i",
            str(src),
            "-c:v",
            "libx264",
            "-crf",
            "20",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-an",
        ]
    elif kind == "brightness_shift":
        cmd += [
            "-vf",
            "eq=brightness=0.06:contrast=1.12",
            "-c:v",
            "libx264",
            "-crf",
            "20",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-an",
        ]
    elif kind == "combined_stress":
        dur = max(0.2, num_frames / max(1.0, fps))
        skip_s = round(dur * 0.10, 3)
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            str(skip_s),
            "-i",
            str(src),
            "-vf",
            "scale=trunc(iw*0.65/2)*2:trunc(ih*0.65/2)*2",
            "-c:v",
            "libx264",
            "-crf",
            "30",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-an",
        ]
    else:
        raise ValueError(f"Unknown distortion: {kind}")
    cmd.append(str(dst))
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({kind}) on {src.name}: {res.stderr.strip()[:200]}")


def _clip_hashes_and_frames(path: Path) -> tuple[np.ndarray, list[int], np.ndarray]:
    frames, _ = decode_5_keyframes(path)
    hashes = []
    motion = []
    prev_small = None
    rgb_arrs = []
    for rgb in frames:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        hashes.append([_dct_hash(small), _dhash(gray)])
        if prev_small is not None:
            motion.append(_dct_hash(small - prev_small))
        prev_small = small
        arr = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        rgb_arrs.append(np.transpose(arr, (2, 0, 1)))
    return np.array(hashes, dtype=np.uint64), motion, np.stack(rgb_arrs, axis=0)


@torch.no_grad()
def _embed_clips(
    model: torch.nn.Module,
    batch_tensors: list[np.ndarray],
    device: torch.device,
    batch_clips: int = 16,
) -> np.ndarray:
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    outs = []
    for i in range(0, len(batch_tensors), batch_clips):
        chunk = np.concatenate(batch_tensors[i : i + batch_clips], axis=0)
        x = torch.from_numpy(chunk).to(device=device, dtype=dtype, non_blocking=True)
        feats = model(x).float()
        feats = torch.nn.functional.normalize(feats, dim=-1).cpu().numpy()
        outs.append(feats.reshape(len(batch_tensors[i : i + batch_clips]), 5, 768))
    return np.concatenate(outs, axis=0)


def run_benchmark(
    datasets: tuple[str, ...] = ("bus", "airtlab"),
    n_per_dataset: int = 50,
    batch_clips: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    for ds in datasets:
        assert_tier1_visual_allowed(ds)

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for ds in datasets:
        m = read_json(MANIFESTS_DIR / f"{ds}.json")
        rows = list(m["rows"])
        rng.shuffle(rows)
        selected.extend(rows[:n_per_dataset])

    if TMP_DIR.exists():
        shutil.rmtree(TMP_DIR)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _load_dinov2(device)

    try:
        orig_hashes, orig_motion, orig_imgs = [], [], []
        dist_records: list[tuple[int, str, Path]] = []
        for idx, r in enumerate(selected):
            src = resolve_preferred_video(r)
            h, mo, arr = _clip_hashes_and_frames(src)
            orig_hashes.append(h)
            orig_motion.append(mo)
            orig_imgs.append(arr)
            nf = int(r.get("num_frames", 48))
            fps = float(r.get("fps", 25.0) or 25.0)
            for kind in DISTORTIONS:
                dst = TMP_DIR / f"{r['dataset']}_{idx:03d}_{kind}.mp4"
                _distort_clip(src, dst, kind, num_frames=nf, fps=fps)
                dist_records.append((idx, kind, dst))

        print(
            f"[stress_test] Generated {len(dist_records)} distorted Tier-1 clips "
            f"({len(selected)} originals x {len(DISTORTIONS)} distortions). Extracting DINOv2 on {device} ...",
            flush=True,
        )
        dist_hashes, dist_motion, dist_imgs = [], [], []
        for _, _, dst in dist_records:
            h, mo, arr = _clip_hashes_and_frames(dst)
            dist_hashes.append(h)
            dist_motion.append(mo)
            dist_imgs.append(arr)

        orig_emb = _embed_clips(model, orig_imgs, device=device, batch_clips=batch_clips)
        dist_emb = _embed_clips(model, dist_imgs, device=device, batch_clips=batch_clips)
        orig_delta = compute_temporal_deltas(orig_emb)
        dist_delta = compute_temporal_deltas(dist_emb)

        pos_by_kind: dict[str, list[float]] = {k: [] for k in DISTORTIONS}
        pos_scores: list[float] = []
        for d_idx, (o_idx, kind, _) in enumerate(dist_records):
            best_score = -1.0
            for sh in (-1, 0, 1):
                xs, ys = max(sh, 0), max(-sh, 0)
                ln = 5 - abs(sh)
                raw_d = np.bitwise_count(
                    orig_hashes[o_idx][xs : xs + ln] ^ dist_hashes[d_idx][ys : ys + ln]
                )
                ph_m = float(raw_d[:, 0].mean())
                dh_m = float(raw_d[:, 1].mean())
                md = [
                    (u ^ v).bit_count()
                    for u, v in zip(orig_motion[o_idx][xs:], dist_motion[d_idx][ys:])
                ]
                mot_m = sum(md) / len(md) if md else 64.0
                am, _, ad = _aligned_dinov2_metrics(
                    orig_emb[o_idx], dist_emb[d_idx], orig_delta[o_idx], dist_delta[d_idx], sh
                )
                sc = compute_dup_score(ph_m, dh_m, mot_m, am, ad)
                best_score = max(best_score, sc)
            pos_by_kind[kind].append(best_score)
            pos_scores.append(best_score)
    finally:
        if TMP_DIR.exists():
            shutil.rmtree(TMP_DIR, ignore_errors=True)

    # Pair with the 150 human-verified Tier-1 hard negatives (excluding cross-cam spot-check).
    sample = read_json(SAMPLE_PATH, {"pairs": []})
    labels = read_json(LABELS_PATH, {})
    neg_scores = [
        float(p["dup_score"])
        for p in sample["pairs"]
        if p.get("stratum") != "bus_cross_cam_check"
        and labels.get(p["id"], {}).get("decision") in ("different", "same_scene")
    ]

    cal = read_json(MANIFESTS_DIR / "dedup_calibration.json", {})
    tau_star = float(cal.get("tau_star", 0.75))

    y = np.array([1] * len(pos_scores) + [0] * len(neg_scores), dtype=int)
    s = np.array(pos_scores + neg_scores, dtype=np.float64)

    def _eval_at(tau: float) -> dict[str, Any]:
        pred = (s >= tau).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        fpr = fp / max(1, fp + tn)
        f1 = 2 * prec * rec / max(1e-12, prec + rec)
        return {
            "threshold": round(tau, 4),
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "fpr": round(fpr, 4),
            "f1": round(f1, 4),
        }

    per_distortion = {}
    for kind in DISTORTIONS:
        arr = np.array(pos_by_kind[kind], dtype=np.float64)
        per_distortion[kind] = {
            "n_pairs": len(arr),
            "recall_at_tau_star": round(float((arr >= tau_star).mean()), 4),
            "recall_at_0.65": round(float((arr >= 0.65).mean()), 4),
            "mean_dup_score": round(float(arr.mean()), 4),
            "min_dup_score": round(float(arr.min()), 4),
        }

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "datasets": list(datasets),
        "dinov2_model": DINO_MODEL_NAME,
        "device_used": str(device),
        "n_originals": len(selected),
        "n_positive_distorted_pairs": len(pos_scores),
        "n_human_verified_tier1_negatives": len(neg_scores),
        "tau_star": tau_star,
        "roc_auc": round(float(roc_auc_score(y, s)), 5),
        "pr_auc": round(float(average_precision_score(y, s)), 5),
        "metrics_at_tau_star": _eval_at(tau_star),
        "metrics_at_0.65": _eval_at(0.65),
        "per_distortion": per_distortion,
    }
    write_json(OUT_PATH, report)
    m = report["metrics_at_tau_star"]
    print(
        f"[stress_test] ROC-AUC={report['roc_auc']} PR-AUC={report['pr_auc']} | "
        f"@tau*={tau_star}: P={m['precision']} R={m['recall']} FPR={m['fpr']} F1={m['f1']} -> {OUT_PATH.name}",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Tier-1 synthetic-duplicate recall benchmark")
    parser.add_argument("--n-per-dataset", type=int, default=50)
    parser.add_argument("--batch-clips", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_benchmark(
        n_per_dataset=args.n_per_dataset,
        batch_clips=args.batch_clips,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
