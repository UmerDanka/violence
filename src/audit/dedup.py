"""Headless two-level deduplication: SHA-256 + 5-keyframe pHash/dHash + DINOv2 ViT-B/14.

All frame decoding happens purely in RAM. ZERO image files are written to disk.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
import torch

from .common import (
    ALL_DATASETS,
    CACHE_DIR,
    DRAFTS_DIR,
    MANIFESTS_DIR,
    Components,
    acquired_datasets,
    pair_id,
    read_json,
    resolve_preferred_video,
    write_csv,
    write_json,
)

FP_DIR = CACHE_DIR / "fingerprints"
DINO_DIR = CACHE_DIR / "dinov2"
FP_VERSION = "5x0-100:ph64:dh64:th64:v1"
DINO_MODEL_NAME = "vit_base_patch14_dinov2.lvd142m"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _dct_hash(small_f32: np.ndarray) -> int:
    low = cv2.dct(small_f32)[:8, :8]
    bits = (low > np.median(low)).astype(np.uint8)
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def _dhash(gray: np.ndarray) -> int:
    thumb = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (thumb[:, 1:] > thumb[:, :-1]).astype(np.uint8)
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def decode_5_keyframes(path: Path) -> tuple[list[np.ndarray], int]:
    """Decode 5 uniformly spaced keyframes (0%, 25%, 50%, 75%, 100%) strictly in RAM."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        frames = [f.to_ndarray(format="rgb24") for f in container.decode(stream)]
    if len(frames) < 5:
        raise ValueError(f"Video has < 5 frames ({len(frames)}): {path}")
    indices = np.rint(np.linspace(0, len(frames) - 1, 5)).astype(int).tolist()
    return [frames[i] for i in indices], len(frames)


def compute_fingerprint(row: dict[str, Any]) -> dict[str, Any]:
    fp_path = FP_DIR / f"{row['sha256']}.json"
    cached = read_json(fp_path)
    if cached and cached.get("version") == FP_VERSION:
        return cached
    path = resolve_preferred_video(row)
    frames, total_frames = decode_5_keyframes(path)
    hashes = []
    motion = []
    prev_small = None
    for rgb in frames:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        hashes.append([_dct_hash(small), _dhash(gray)])
        if prev_small is not None:
            motion.append(_dct_hash(small - prev_small))
        prev_small = small
    fp = {
        "version": FP_VERSION,
        "total_frames": total_frames,
        "hashes": hashes,
        "motion": motion,
    }
    write_json(fp_path, fp)
    return fp


def _load_dinov2(device: torch.device) -> torch.nn.Module:
    import timm

    model = timm.create_model(
        DINO_MODEL_NAME,
        pretrained=True,
        num_classes=0,
        img_size=224,
        dynamic_img_size=True,
    )
    model.eval().to(device)
    if device.type == "cuda":
        model.half()
    return model


@torch.no_grad()
def extract_dinov2_embeddings(
    rows: list[dict[str, Any]], device: torch.device, batch_clips: int = 8
) -> np.ndarray:
    """Return (N, 5, 768) L2-normalized float32 embeddings (cached per SHA-256)."""
    DINO_DIR.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    out = np.zeros((n, 5, 768), dtype=np.float32)
    missing_indices: list[int] = []

    for i, r in enumerate(rows):
        emb_file = DINO_DIR / f"{r['sha256']}.npy"
        if emb_file.exists():
            arr = np.load(emb_file)
            if arr.shape == (5, 768):
                out[i] = arr.astype(np.float32)
                continue
        missing_indices.append(i)

    if not missing_indices:
        print(f"[DINOv2] All {n} clip embeddings loaded from cache.", flush=True)
        return out

    print(
        f"[DINOv2] Extracting {len(missing_indices)}/{n} clips on {device} "
        f"({DINO_MODEL_NAME}) ...",
        flush=True,
    )
    model = _load_dinov2(device)

    def _prep_clip(idx: int) -> tuple[int, np.ndarray]:
        path = resolve_preferred_video(rows[idx])
        frames, _ = decode_5_keyframes(path)
        arr = np.stack(
            [
                cv2.resize(f, (224, 224), interpolation=cv2.INTER_AREA)
                for f in frames
            ],
            axis=0,
        ).astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        # (5, 3, 224, 224)
        return idx, np.transpose(arr, (0, 3, 1, 2))

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    done = 0
    for start in range(0, len(missing_indices), batch_clips):
        chunk = missing_indices[start : start + batch_clips]
        with ThreadPoolExecutor(max_workers=4) as pool:
            prepped = list(pool.map(_prep_clip, chunk))
        batch_np = np.concatenate([x for _, x in prepped], axis=0)
        x = torch.from_numpy(batch_np).to(device=device, dtype=dtype, non_blocking=True)
        feats = model(x).float()
        feats = torch.nn.functional.normalize(feats, dim=-1).cpu().numpy()
        feats = feats.reshape(len(chunk), 5, 768)
        for k, (idx, _) in enumerate(prepped):
            out[idx] = feats[k]
            np.save(DINO_DIR / f"{rows[idx]['sha256']}.npy", feats[k].astype(np.float16))
        done += len(chunk)
        if done % 200 == 0 or done == len(missing_indices):
            print(f"  [DINOv2] {done}/{len(missing_indices)} clips embedded", flush=True)
    return out


def find_candidates(
    rows: list[dict[str, Any]],
    fps: list[dict[str, Any]],
    embs: np.ndarray | None,
    ph_thresh: int = 8,
    dh_thresh: int = 8,
    min_hash_hits: int = 3,
    dino_within_mean: float = 0.92,
    dino_within_frame: float = 0.93,
    dino_cross_mean: float = 0.90,
    dino_cross_frame: float = 0.92,
) -> list[dict[str, Any]]:
    """Combine pHash/dHash aligned hits and optional DINOv2 ViT-B/14 cosine similarity."""
    n = len(rows)
    ids = [r["video_id"] for r in rows]
    ds_arr = [r["dataset"] for r in rows]
    base = Components(rows)
    sig = np.array([fp["hashes"] for fp in fps], dtype=np.uint64)  # (N, 5, 2)
    motion_list = [fp["motion"] for fp in fps]
    mean_sim = None
    if embs is not None:
        mean_emb = embs.mean(axis=1)
        mean_emb /= np.linalg.norm(mean_emb, axis=-1, keepdims=True) + 1e-8
        mean_sim = mean_emb @ mean_emb.T  # (N, N)
    pairs: dict[str, dict[str, Any]] = {}

    for i in range(n - 1):
        a_id = ids[i]
        a_ds = ds_arr[i]
        # 1) pHash / dHash aligned match (±1 sample offset)
        best_hash_j: dict[int, tuple[int, float, float, int]] = {}
        for shift in (-1, 0, 1):
            x, y = max(shift, 0), max(-shift, 0)
            length = 5 - abs(shift)
            dist = np.bitwise_count(
                sig[i, x : x + length] ^ sig[i + 1 :, y : y + length]
            )
            within = (dist[:, :, 0] <= ph_thresh) & (dist[:, :, 1] <= dh_thresh)
            hits_arr = within.sum(axis=1)
            for off in np.flatnonzero(hits_arr >= min_hash_hits):
                j = i + 1 + int(off)
                if base.root(a_id) == base.root(ids[j]):
                    continue
                p_mean, d_mean = dist[off].mean(axis=0).round(2).tolist()
                hits = int(hits_arr[off])
                old = best_hash_j.get(j)
                if old is None or (-hits, p_mean + d_mean) < (-old[0], old[1] + old[2]):
                    best_hash_j[j] = (hits, p_mean, d_mean, shift)

        # 2) DINOv2 ViT-B/14 similarity check (when embeddings are available)
        dino_hits: set[int] = set()
        if embs is not None and mean_sim is not None:
            row_sim = mean_sim[i, i + 1 :]
            same_ds = np.array([ds_arr[j] == a_ds for j in range(i + 1, n)])
            dino_thresh = np.where(same_ds, dino_within_mean, dino_cross_mean)
            dino_hits = {
                (i + 1 + int(off)) for off in np.flatnonzero(row_sim >= dino_thresh)
            }

            # Also check aligned frame-level cosine for promising pairs (mean >= 0.85)
            frame_probe = {
                (i + 1 + int(off)) for off in np.flatnonzero(row_sim >= 0.85)
            } - dino_hits
            for j in frame_probe:
                if base.root(a_id) == base.root(ids[j]):
                    continue
                f_thresh = dino_within_frame if ds_arr[j] == a_ds else dino_cross_frame
                f_cos = (embs[i] * embs[j]).sum(axis=-1)
                if int((f_cos >= f_thresh).sum()) >= 3:
                    dino_hits.add(j)

        candidate_js = set(best_hash_j.keys()) | dino_hits
        for j in candidate_js:
            b_id = ids[j]
            if base.root(a_id) == base.root(b_id):
                continue
            key = pair_id(a_id, b_id)
            if embs is not None and mean_sim is not None:
                cos_mean: float | None = float(round(float(mean_sim[i, j]), 4))
                f_cos = (embs[i] * embs[j]).sum(axis=-1)
                cos_max: float | None = float(round(float(f_cos.max()), 4))
            else:
                cos_mean = None
                cos_max = None
            is_cross = a_ds != ds_arr[j]

            if j in best_hash_j:
                hits, p_mean, d_mean, shift = best_hash_j[j]
                deltas = [
                    (u ^ v).bit_count()
                    for u, v in zip(
                        motion_list[i][max(shift, 0) :],
                        motion_list[j][max(-shift, 0) :],
                    )
                ]
                motion_dist = round(sum(deltas) / len(deltas), 1) if deltas else 64.0
                source = "phash+dinov2" if j in dino_hits else "phash"
            else:
                hits = 0
                p_mean, d_mean, shift, motion_dist = 64.0, 64.0, 0, 64.0
                source = "dinov2"

            priority = bool(
                is_cross
                or (j in best_hash_j and (motion_dist <= 20.0 or max(p_mean, d_mean) <= 2.0))
                or (
                    j in dino_hits
                    and cos_mean is not None
                    and cos_mean >= (dino_cross_mean if is_cross else 0.96)
                )
            )
            pairs[key] = {
                "id": key,
                "a": a_id,
                "b": b_id,
                "dataset_a": a_ds,
                "dataset_b": ds_arr[j],
                "is_cross_dataset": is_cross,
                "source": source,
                "phash": p_mean,
                "dhash": d_mean,
                "hits": hits,
                "offset": shift,
                "motion": motion_dist,
                "dino_mean_cos": cos_mean,
                "dino_max_cos": cos_max,
                "priority": priority,
            }

    return sorted(
        pairs.values(),
        key=lambda p: (
            not p["is_cross_dataset"],
            not p["priority"],
            -(p["dino_mean_cos"] if p["dino_mean_cos"] is not None else -1.0),
            p["motion"],
            p["id"],
        ),
    )


def run_dedup(
    datasets: list[str] | None = None,
    batch_clips: int = 8,
    skip_dinov2: bool = False,
) -> dict[str, Any]:
    targets = datasets or acquired_datasets()
    rows: list[dict[str, Any]] = []
    sources: dict[str, str] = {}
    for ds in targets:
        data = read_json(MANIFESTS_DIR / f"{ds}.json")
        if not data:
            continue
        sources[ds] = str(len(data["rows"]))
        rows.extend(data["rows"])

    if not rows:
        raise ValueError("No dataset manifests found.")

    print(f"[Dedup] Computing 5-keyframe pHash/dHash for {len(rows)} clips in RAM ...", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        fps = list(pool.map(compute_fingerprint, rows))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if skip_dinov2:
        print("[DINOv2] Skipped (will run on SACF CUDA GPU).", flush=True)
        embs = None
    else:
        embs = extract_dinov2_embeddings(rows, device=device, batch_clips=batch_clips)

    # Exact SHA-256 duplicates
    by_sha: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_sha[r["sha256"]].append(r)
    exact_groups = [g for g in by_sha.values() if len(g) > 1]
    exact_within = Counter()
    exact_cross = Counter()
    for g in exact_groups:
        dss = sorted({r["dataset"] for r in g})
        if len(dss) == 1:
            exact_within[dss[0]] += 1
        else:
            for a, b in combinations(dss, 2):
                exact_cross[f"{a}/{b}"] += 1

    print("[Dedup] Running within-dataset & cross-dataset candidate matching ...", flush=True)
    pairs = find_candidates(rows, fps, embs)

    # Full 21-pair cross-dataset matrix across ALL 7 target datasets
    lookup = {r["video_id"]: r for r in rows}
    within_all = Counter()
    within_pri = Counter()
    within_boundary = Counter()
    cross_all = Counter()
    cross_pri = Counter()
    by_source = Counter()

    for p in pairs:
        by_source[p["source"]] += 1
        if p["is_cross_dataset"]:
            k = "/".join(sorted((p["dataset_a"], p["dataset_b"])))
            cross_all[k] += 1
            if p["priority"]:
                cross_pri[k] += 1
        else:
            ds = p["dataset_a"]
            within_all[ds] += 1
            if p["priority"]:
                within_pri[ds] += 1
            if (
                lookup[p["a"]].get("official_split")
                != lookup[p["b"]].get("official_split")
                and lookup[p["a"]].get("official_split")
                and lookup[p["b"]].get("official_split")
            ):
                within_boundary[ds] += 1

    matrix_21 = {}
    acquired_set = set(targets)
    for a, b in combinations(sorted(ALL_DATASETS), 2):
        k = f"{a}/{b}"
        if a in acquired_set and b in acquired_set:
            matrix_21[k] = {
                "status": "audited",
                "exact_sha256_groups": exact_cross.get(k, 0),
                "candidate_pairs": cross_all.get(k, 0),
                "priority_pairs": cross_pri.get(k, 0),
            }
        else:
            matrix_21[k] = {"status": "not_yet_acquired"}

    # Bus Violence multi-camera template summary
    bus_rows = [r for r in rows if r["dataset"] == "bus"]
    if bus_rows:
        write_csv(
            DRAFTS_DIR / "bus_events_template.csv",
            [
                {
                    "rel_path": r["rel_path"],
                    "official_split": r.get("official_split", ""),
                    "width": r.get("width", 0),
                    "height": r.get("height", 0),
                    "num_frames": r.get("num_frames", 0),
                    "event_id": "",
                }
                for r in bus_rows
            ],
            ["rel_path", "official_split", "width", "height", "num_frames", "event_id"],
        )

    # Full candidate list stored in gitignored cache; compact summaries tracked in git.
    write_json(CACHE_DIR / "audit_candidates.json", {"pairs": pairs, "sources": sources})

    summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "fingerprint_version": FP_VERSION,
        "dinov2_model": None if skip_dinov2 else DINO_MODEL_NAME,
        "dinov2_status": "pending_sacf_gpu" if skip_dinov2 else "completed",
        "device_used": str(device),
        "total_clips_audited": len(rows),
        "datasets_audited": sorted(targets),
        "datasets_pending": sorted(set(ALL_DATASETS) - set(targets)),
        "exact_sha256_duplicate_groups": len(exact_groups),
        "exact_sha256_within": dict(exact_within),
        "exact_sha256_cross": dict(exact_cross),
        "total_candidate_pairs": len(pairs),
        "total_priority_pairs": sum(p["priority"] for p in pairs),
        "candidates_by_detector": dict(by_source),
        "within_dataset": {
            ds: {
                "exact_sha256_groups": exact_within.get(ds, 0),
                "candidate_pairs": within_all.get(ds, 0),
                "priority_pairs": within_pri.get(ds, 0),
                "official_split_boundary_candidates": within_boundary.get(ds, 0),
            }
            for ds in sorted(targets)
        },
        "cross_dataset_21_pairs": matrix_21,
    }
    write_json(MANIFESTS_DIR / "audit_summary.json", summary)
    print(
        f"[OK] Audit complete: {len(rows)} clips | exact_dup_groups={len(exact_groups)} | "
        f"candidates={len(pairs)} (priority={summary['total_priority_pairs']}) | "
        f"detectors={dict(by_source)}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-level pHash/dHash + DINOv2 ViT-B/14 audit")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--batch-clips", type=int, default=8)
    parser.add_argument(
        "--skip-dinov2",
        action="store_true",
        help="Run SHA-256 + 5-keyframe pHash/dHash only (defer DINOv2 ViT-B/14 to CUDA GPU)",
    )
    args = parser.parse_args()
    run_dedup(
        datasets=args.datasets,
        batch_clips=args.batch_clips,
        skip_dinov2=args.skip_dinov2,
    )


if __name__ == "__main__":
    main()
