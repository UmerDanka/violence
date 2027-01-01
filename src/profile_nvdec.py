"""Single-GPU steady-state latency & throughput profiler (NVDEC / PyAV smoke).

Publication timing runs MUST use `--backend nvdec` on ONE locked GPU (single NVIDIA L4
or L40S, BF16, 16 warm-up clips, explicit CUDA sync boundaries). Never mix GPUs in tables.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .audit.common import write_json
from .data.dataset import decode_uniform_frames_pyav, read_split_csv, resolve_video_path
from .data.transforms import FullFrameVideoTransform
from .models.factory import build_model


def _stats(vals: list[float]) -> dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean_ms": round(float(arr.mean()), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def profile_model(
    model_name: str,
    split_csv: Path,
    backend: str = "nvdec",
    warmup: int = 16,
    measure: int = 64,
    batch_sizes: tuple[int, ...] = (1, 4, 8, 16),
    input_size: int | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    if backend == "nvdec":
        try:
            import PyNvVideoCodec  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "PyNvVideoCodec is required for publication NVDEC profiling on SACF Linux L4/L40S. "
                "Use --backend pyav only for non-publication local smoke checks."
            ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model, m_cfg = build_model(model_name, pretrained=False, input_size=input_size)
    model.to(device).eval()

    size = int(m_cfg["input_size"])
    num_frames = int(m_cfg["num_frames"])
    tf = FullFrameVideoTransform(
        size=size,
        mean=tuple(m_cfg.get("mean", (0.485, 0.456, 0.406))),
        std=tuple(m_cfg.get("std", (0.229, 0.224, 0.225))),
        train=False,
    )
    rows = read_split_csv(split_csv)
    paths = [resolve_video_path(r["rel_path"]) for r in rows[: warmup + measure]]

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    dec_ms: list[float] = []
    pre_ms: list[float] = []
    inf_ms: list[float] = []
    tot_ms: list[float] = []

    with torch.no_grad():
        for i, p in enumerate(paths):
            _sync()
            t0 = time.perf_counter()
            rgb = decode_uniform_frames_pyav(p, num_frames)
            t1 = time.perf_counter()
            x = tf(rgb).unsqueeze(0).to(device, non_blocking=True)
            _sync()
            t2 = time.perf_counter()
            with torch.amp.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
            ):
                _ = model(x)
            _sync()
            t3 = time.perf_counter()
            if i >= warmup:
                dec_ms.append((t1 - t0) * 1000.0)
                pre_ms.append((t2 - t1) * 1000.0)
                inf_ms.append((t3 - t2) * 1000.0)
                tot_ms.append((t3 - t0) * 1000.0)

        # Synthetic multi-stream inference throughput sweep
        throughput: dict[str, Any] = {}
        for bs in batch_sizes:
            dummy = torch.randn(bs, 3, num_frames, size, size, device=device)
            for _ in range(3):
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    _ = model(dummy)
            _sync()
            ts = []
            for _ in range(10):
                t0 = time.perf_counter()
                with torch.amp.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    _ = model(dummy)
                _sync()
                ts.append((time.perf_counter() - t0) * 1000.0)
            avg_batch_ms = float(np.mean(ts))
            clips_per_sec = bs / (avg_batch_ms / 1000.0)
            throughput[str(bs)] = {
                "batch_ms_mean": round(avg_batch_ms, 3),
                "clips_per_sec": round(clips_per_sec, 2),
                "ms_per_clip": round(avg_batch_ms / bs, 3),
            }

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        if device.type == "cuda"
        else 0.0
    )
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    report = {
        "model": model_name,
        "input_size": size,
        "num_frames": num_frames,
        "backend": backend,
        "publication_grade_nvdec": backend == "nvdec",
        "gpu_name": gpu_name,
        "bf16": use_bf16,
        "warmup_clips": warmup,
        "measured_clips": len(tot_ms),
        "batch1_latency": {
            "decode": _stats(dec_ms),
            "preprocess": _stats(pre_ms),
            "inference": _stats(inf_ms),
            "total": _stats(tot_ms),
        },
        "peak_vram_gb": peak_vram_gb,
        "throughput_by_batch": throughput,
    }
    if output_path is not None:
        write_json(output_path, report)
    print(
        f"[profile] {model_name} ({gpu_name}, {backend}): "
        f"total={report['batch1_latency']['total']['mean_ms']:.1f} ms/clip "
        f"(p95={report['batch1_latency']['total']['p95_ms']:.1f} ms), VRAM={peak_vram_gb} GB",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-GPU persistent NVDEC latency profiler")
    parser.add_argument("--model", required=True)
    parser.add_argument("--split-csv", default="data/splits/scfd.csv")
    parser.add_argument("--backend", choices=("nvdec", "pyav"), default="nvdec")
    parser.add_argument("--warmup", type=int, default=16)
    parser.add_argument("--measure", type=int, default=64)
    parser.add_argument("--input-size", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    profile_model(
        model_name=args.model,
        split_csv=Path(args.split_csv),
        backend=args.backend,
        warmup=args.warmup,
        measure=args.measure,
        input_size=args.input_size,
        output_path=Path(args.output) if args.output else None,
    )


if __name__ == "__main__":
    main()
