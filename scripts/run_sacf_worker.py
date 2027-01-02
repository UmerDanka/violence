"""Resumable multi-GPU shard runner for SACF jobs listed in results/sacf_queue.json."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def resolve_batch_size(job: dict[str, Any], requested: str) -> int:
    """Auto-select per-step batch size targeting 24 GB NVIDIA L4 BF16 (eff_bs=16)."""
    if requested.strip().lower() != "auto":
        return int(requested)
    model = str(job["model"])
    input_size = job.get("input_size")
    if model in ("vjepa_2_1_l", "internvideo_next_b"):
        return 4
    if model == "videomamba_s":
        return 8
    if model == "vjepa_2_1_b" and input_size != 224:
        return 8
    return 16


def load_jobs(
    queue_path: Path,
    phase: str | None,
    shard: str,
    models: set[str] | None = None,
    datasets: set[str] | None = None,
) -> list[dict[str, Any]]:
    data = json.loads(queue_path.read_text(encoding="utf-8"))
    jobs = list(data["jobs"])
    if phase:
        jobs = [j for j in jobs if j["phase"] == phase]
    if models:
        jobs = [j for j in jobs if j["model"] in models]
    if datasets:
        jobs = [j for j in jobs if j["dataset"] in datasets]
    part_s, total_s = shard.split("/", 1)
    part, total = int(part_s), int(total_s)
    if not (0 <= part < total):
        raise ValueError(f"Invalid shard '{shard}' (expected 0<=i<n)")
    return [j for idx, j in enumerate(jobs) if idx % total == part]


def build_command(
    job: dict[str, Any],
    batch_size: int,
    num_workers: int,
    decoder: str,
    resume: bool,
    decoded_cache: str = "data/decoded_cache",
) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "src.train",
        "--dataset",
        job["dataset"],
        "--model",
        job["model"],
        "--fold",
        str(job["fold"]),
        "--split-mode",
        job["split_mode"],
        "--seed",
        str(job["seed"]),
        "--batch-size",
        str(batch_size),
        "--num-workers",
        str(num_workers),
        "--decoder",
        decoder,
        "--decoded-cache",
        decoded_cache,
        "--output-dir",
        job["output_dir"],
    ]
    if job.get("input_size") is not None:
        cmd += ["--input-size", str(job["input_size"])]
    if job.get("static_1f"):
        cmd.append("--static-1f")
    if job.get("phase") in ("e1_official", "e3_res_control"):
        cmd.append("--drop-ckpt-after-eval")
    if resume:
        cmd.append("--resume")
    return cmd


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable SACF multi-GPU shard runner")
    parser.add_argument("--queue", default="results/sacf_queue.json")
    parser.add_argument("--phase", default=None, help="wave1 | wave2 | e1_official | e3_res_control | wave3_ceiling")
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of model names")
    parser.add_argument("--datasets", nargs="*", default=None, help="Optional subset of dataset names")
    parser.add_argument("--shard", default="0/1", help="e.g. 0/4 for GPU 0 of 4")
    parser.add_argument("--batch-size", default="auto", help="'auto' for L4 BF16 or integer")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--decoder", choices=("pyav", "nvdec"), default="pyav")
    parser.add_argument("--decoded-cache", default="data/decoded_cache")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    model_filter = set(args.models) if args.models else None
    dataset_filter = set(args.datasets) if args.datasets else None
    jobs = load_jobs(
        Path(args.queue), args.phase, args.shard, models=model_filter, datasets=dataset_filter
    )
    print(f"[worker] phase={args.phase or 'all'} shard={args.shard} -> {len(jobs)} jobs", flush=True)
    completed = 0
    skipped = 0
    for j in jobs:
        out_dir = Path(j["output_dir"])
        if (out_dir / "summary.json").exists():
            skipped += 1
            continue
        resume = (out_dir / "last.pt").exists()
        bs = resolve_batch_size(j, str(args.batch_size))
        cmd = build_command(j, bs, args.num_workers, args.decoder, resume, decoded_cache=args.decoded_cache)
        if args.dry_run:
            print("  DRY:", " ".join(cmd), flush=True)
            continue
        t0 = time.perf_counter()
        print(f"  RUN [{j['id']}] {j['model']} / {j['dataset']} fold={j['fold']} bs={bs} ...", flush=True)
        res = subprocess.run(cmd, check=False)
        dt = time.perf_counter() - t0
        if res.returncode != 0:
            print(f"  FAIL [{j['id']}] exit={res.returncode} ({dt:.1f}s)", file=sys.stderr, flush=True)
            sys.exit(res.returncode)
        completed += 1
        print(f"  OK   [{j['id']}] ({dt:.1f}s)", flush=True)
    print(f"[worker] Done: completed={completed}, skipped={skipped}, total={len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
