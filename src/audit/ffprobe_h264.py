"""ffprobe codec audit, H.264 High@L5.1 NVDEC standardization, and PSNR/SSIM spot-check."""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

from .common import (
    H264_CACHE_DIR,
    MANIFESTS_DIR,
    REPO_ROOT,
    acquired_datasets,
    read_json,
    resolve_raw_path,
    write_json,
)

COMPLIANT_PROFILES = {"Baseline", "Constrained Baseline", "Main", "High"}


def probe_clip(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,profile,level,pix_fmt,width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
        "-show_entries",
        "format=format_name,size,duration",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not res.stdout.strip():
        return {"error": res.stderr.strip() or f"ffprobe exit {res.returncode}"}
    data = json.loads(res.stdout)
    streams = data.get("streams") or []
    if not streams:
        return {"error": "no video stream"}
    s = streams[0]
    fmt = data.get("format", {})

    def _parse_fps(val: str | None) -> float:
        if not val or val in ("0/0", "N/A"):
            return 0.0
        try:
            return float(Fraction(val))
        except (ValueError, ZeroDivisionError):
            return 0.0

    fps = _parse_fps(s.get("avg_frame_rate")) or _parse_fps(s.get("r_frame_rate"))
    dur = float(s.get("duration") or fmt.get("duration") or 0.0)
    nb_raw = s.get("nb_frames")
    if nb_raw and str(nb_raw).isdigit():
        num_frames = int(nb_raw)
    elif fps > 0 and dur > 0:
        num_frames = max(1, round(fps * dur))
    else:
        # Exact packet count fallback
        cnt = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "default=nokey=1:noprint_wrappers=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        num_frames = int(cnt.stdout.strip()) if cnt.stdout.strip().isdigit() else 0

    return {
        "codec_name": str(s.get("codec_name", "")),
        "profile": str(s.get("profile", "")),
        "level": int(s.get("level", -1)) if str(s.get("level", "")).lstrip("-").isdigit() else -1,
        "pix_fmt": str(s.get("pix_fmt", "")),
        "width": int(s.get("width", 0)),
        "height": int(s.get("height", 0)),
        "fps": round(fps, 3),
        "num_frames": num_frames,
        "duration": round(dur, 3),
        "format_name": str(fmt.get("format_name", "")),
        "size_bytes": int(fmt.get("size", 0)),
    }


def classify_compliance(path: Path, meta: dict[str, Any]) -> str:
    """Return 'compliant', 'remux_mp4', 'transcode_h264', or 'error'."""
    if "error" in meta:
        return "error"
    w, h = meta["width"], meta["height"]
    codec_ok = (
        meta["codec_name"] == "h264"
        and meta["profile"] in COMPLIANT_PROFILES
        and 0 < meta["level"] <= 51
        and meta["pix_fmt"] == "yuv420p"
        and w > 0
        and h > 0
        and w % 2 == 0
        and h % 2 == 0
    )
    if not codec_ok:
        return "transcode_h264"
    if path.suffix.lower() != ".mp4":
        return "remux_mp4"
    return "compliant"


def standardize_clip(src: Path, dst: Path, action: str) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return "cached"
    tmp = dst.with_suffix(".tmp.mp4")
    if action == "remux_mp4":
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(src),
            "-c:v",
            "copy",
            "-movflags",
            "+faststart",
            "-an",
            str(tmp),
        ]
    else:
        # Preserve native resolution (pad by 1px if odd dimension) & native frame rate.
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(src),
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            "libx264",
            "-profile:v",
            "high",
            "-level:v",
            "5.1",
            "-crf",
            "18",
            "-preset",
            "slow",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            str(tmp),
        ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        tmp.unlink(missing_ok=True)
        # If lossless remux fails (e.g. quirky AVI bitstream), fall back to H.264 transcode.
        if action == "remux_mp4":
            return standardize_clip(src, dst, "transcode_h264")
        return f"error: {res.stderr.strip()[:200]}"
    tmp.replace(dst)
    return action


def measure_psnr_ssim(ref: Path, enc: Path) -> dict[str, float] | None:
    cmd = [
        "ffmpeg",
        "-v",
        "info",
        "-i",
        str(enc),
        "-i",
        str(ref),
        "-lavfi",
        "[0:v][1:v]ssim;[0:v][1:v]psnr",
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    psnr_m = re.search(r"average:([0-9.]+|inf)", res.stderr)
    ssim_m = re.search(r"All:([0-9.]+)", res.stderr)
    if not psnr_m or not ssim_m:
        return None
    psnr_val = 99.9 if psnr_m.group(1) == "inf" else float(psnr_m.group(1))
    return {"psnr_db": round(psnr_val, 3), "ssim": round(float(ssim_m.group(1)), 5)}


def verify_hw_decode(path: Path) -> bool:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-hwaccel",
        "cuda",
        "-i",
        str(path),
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return res.returncode == 0


def run_audit(
    datasets: list[str] | None = None,
    workers: int = 8,
    transcode_workers: int = 4,
    skip_standardize: bool = False,
) -> dict[str, Any]:
    targets = datasets or acquired_datasets()
    audit_report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "datasets": {},
    }
    transcoded_pairs: list[tuple[str, Path, Path]] = []
    hw_check_samples: list[tuple[str, Path]] = []

    for ds in targets:
        manifest_path = MANIFESTS_DIR / f"{ds}.json"
        data = read_json(manifest_path)
        rows = data["rows"]
        paths = [resolve_raw_path(r) for r in rows]

        with ThreadPoolExecutor(max_workers=workers) as pool:
            metas = list(pool.map(probe_clip, paths))

        codecs = Counter()
        resolutions = Counter()
        actions = Counter()
        errors = []
        todo: list[tuple[int, Path, Path, str]] = []

        for idx, (row, p, meta) in enumerate(zip(rows, paths, metas)):
            act = classify_compliance(p, meta)
            actions[act] += 1
            if act == "error":
                errors.append({"rel_path": row["rel_path"], "error": meta.get("error")})
                continue
            codecs[f"{meta['codec_name']}:{meta['profile']}:L{meta['level']}:{meta['pix_fmt']}"] += 1
            resolutions[f"{meta['width']}x{meta['height']}"] += 1
            row["width"] = meta["width"]
            row["height"] = meta["height"]
            row["fps"] = meta["fps"]
            row["num_frames"] = meta["num_frames"]
            row["codec_name"] = meta["codec_name"]
            row["profile"] = meta["profile"]
            row["level"] = meta["level"]
            row["pix_fmt"] = meta["pix_fmt"]
            row["compliance"] = act
            if act in ("remux_mp4", "transcode_h264"):
                dst = H264_CACHE_DIR / Path(row["rel_path"]).with_suffix(".mp4")
                todo.append((idx, p, dst, act))

        std_counts = Counter()
        std_errors = []
        if todo and not skip_standardize:
            print(
                f"[{ds}] Standardizing {len(todo)} non-compliant clips to H.264 High@L5.1 ...",
                flush=True,
            )

            def _do_std(item: tuple[int, Path, Path, str]) -> tuple[int, Path, Path, str]:
                i, src, dst, act = item
                return i, src, dst, standardize_clip(src, dst, act)

            with ThreadPoolExecutor(max_workers=transcode_workers) as pool:
                for i, src, dst, status in pool.map(_do_std, todo):
                    std_counts[status] += 1
                    if status.startswith("error:"):
                        std_errors.append({"rel_path": rows[i]["rel_path"], "error": status})
                    else:
                        new_meta = probe_clip(dst)
                        if "error" not in new_meta:
                            rows[i]["width"] = new_meta["width"]
                            rows[i]["height"] = new_meta["height"]
                            rows[i]["fps"] = new_meta["fps"]
                            rows[i]["num_frames"] = new_meta["num_frames"]
                            rows[i]["standardized_path"] = dst.resolve().relative_to(REPO_ROOT).as_posix()
                        if (
                            status in ("transcode_h264", "cached") and todo[0][3] == "transcode_h264"
                        ) or "transcode" in status:
                            transcoded_pairs.append((ds, src, dst))
                        if len(hw_check_samples) < 60:
                            hw_check_samples.append((ds, dst))

        # Add a few compliant raw clips to NVDEC check as well.
        compliant_paths = [
            p for r, p in zip(rows, paths) if r.get("compliance") == "compliant"
        ]
        for sp in compliant_paths[:10]:
            hw_check_samples.append((ds, sp))

        write_json(manifest_path, data)
        frame_counts = [r["num_frames"] for r in rows if r.get("num_frames", 0) > 0]
        audit_report["datasets"][ds] = {
            "total_clips": len(rows),
            "probe_errors": len(errors),
            "probe_error_samples": errors[:10],
            "compliance_counts": dict(actions),
            "standardization_counts": dict(std_counts),
            "standardization_errors": len(std_errors),
            "standardization_error_samples": std_errors[:10],
            "unique_resolutions": len(resolutions),
            "top_resolutions": resolutions.most_common(10),
            "codecs": dict(codecs.most_common(10)),
            "num_frames_min": min(frame_counts) if frame_counts else 0,
            "num_frames_max": max(frame_counts) if frame_counts else 0,
        }
        print(
            f"[ffprobe] {ds}: {len(rows)} clips | actions={dict(actions)} | "
            f"res={len(resolutions)} | frames=[{min(frame_counts)}, {max(frame_counts)}] | "
            f"errors={len(errors)}",
            flush=True,
        )

    # 50-clip PSNR/SSIM spot-check on transcoded clips
    rng = random.Random(42)
    fidelity_samples = []
    if transcoded_pairs:
        chosen = rng.sample(transcoded_pairs, k=min(50, len(transcoded_pairs)))
        for ds, src, dst in chosen:
            m = measure_psnr_ssim(src, dst)
            if m:
                fidelity_samples.append({"dataset": ds, "file": dst.name, **m})

    # NVDEC hardware decode spot-check
    hw_ok = 0
    hw_fail = []
    for ds, p in hw_check_samples[:50]:
        if verify_hw_decode(p):
            hw_ok += 1
        else:
            hw_fail.append({"dataset": ds, "file": p.name})

    fidelity_report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "psnr_ssim_sample_count": len(fidelity_samples),
        "psnr_db_mean": (
            round(sum(x["psnr_db"] for x in fidelity_samples) / len(fidelity_samples), 3)
            if fidelity_samples
            else None
        ),
        "psnr_db_min": (
            min(x["psnr_db"] for x in fidelity_samples) if fidelity_samples else None
        ),
        "ssim_mean": (
            round(sum(x["ssim"] for x in fidelity_samples) / len(fidelity_samples), 5)
            if fidelity_samples
            else None
        ),
        "ssim_min": (
            min(x["ssim"] for x in fidelity_samples) if fidelity_samples else None
        ),
        "nvdec_check_tested": len(hw_check_samples[:50]),
        "nvdec_check_passed": hw_ok,
        "nvdec_check_failed": hw_fail,
        "samples": fidelity_samples[:50],
    }

    write_json(MANIFESTS_DIR / "ffprobe_audit.json", audit_report)
    write_json(MANIFESTS_DIR / "h264_fidelity_report.json", fidelity_report)
    print(
        f"[fidelity] PSNR/SSIM on {len(fidelity_samples)} clips: "
        f"mean PSNR={fidelity_report['psnr_db_mean']} dB, mean SSIM={fidelity_report['ssim_mean']} | "
        f"NVDEC={hw_ok}/{len(hw_check_samples[:50])}",
        flush=True,
    )
    return audit_report


def main() -> None:
    parser = argparse.ArgumentParser(description="ffprobe audit & H.264 High@L5.1 standardization")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--transcode-workers", type=int, default=4)
    parser.add_argument("--skip-standardize", action="store_true")
    args = parser.parse_args()
    run_audit(
        datasets=args.datasets,
        workers=args.workers,
        transcode_workers=args.transcode_workers,
        skip_standardize=args.skip_standardize,
    )


if __name__ == "__main__":
    main()
