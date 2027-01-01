"""Phase 1 dataset verification and headless acquisition (local, RWF-2000, Hockey Fight)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import requests

from .common import (
    INCOMING_DIR,
    LOCAL_VERIFIED_DATASETS,
    MANIFESTS_DIR,
    RAW_DIR,
    file_digest,
    load_dataset_cfg,
    make_video_id,
    read_json,
    resolve_raw_path,
    write_json,
)

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v"}


def find_7z() -> str:
    on_path = shutil.which("7z") or shutil.which("7za")
    if on_path:
        return on_path
    win_default = Path(r"C:\Program Files\7-Zip\7z.exe")
    if win_default.exists():
        return str(win_default)
    raise FileNotFoundError("7-Zip executable (7z.exe) not found on PATH or C:\\Program Files\\7-Zip\\.")


def verify_local(datasets: tuple[str, ...] = LOCAL_VERIFIED_DATASETS) -> dict[str, Any]:
    """Re-verify SHA-256 of every clip in already-downloaded local datasets."""
    summary: dict[str, Any] = {}
    for ds in datasets:
        cfg = load_dataset_cfg(ds)
        manifest_path = MANIFESTS_DIR / f"{ds}.json"
        data = read_json(manifest_path)
        if not data or "rows" not in data:
            raise FileNotFoundError(f"Missing manifest: {manifest_path}")
        rows = data["rows"]
        mismatches = 0
        missing = 0

        def _check(row: dict[str, Any]) -> str:
            p = resolve_raw_path(row)
            if not p.exists():
                return "missing"
            return "ok" if file_digest(p, "sha256") == row["sha256"] else "mismatch"

        with ThreadPoolExecutor(max_workers=8) as pool:
            for status in pool.map(_check, rows):
                if status == "missing":
                    missing += 1
                elif status == "mismatch":
                    mismatches += 1

        nv = sum(r["label"] == 0 for r in rows)
        v = sum(r["label"] == 1 for r in rows)
        exp_nv = int(cfg["expected_counts"]["non_violent"])
        exp_v = int(cfg["expected_counts"]["violent"])
        if missing or mismatches or nv != exp_nv or v != exp_v:
            raise ValueError(
                f"{ds} verification failed: missing={missing}, mismatches={mismatches}, "
                f"counts=({nv}, {v}) vs expected=({exp_nv}, {exp_v})"
            )

        # Ensure normalized manifest metadata fields exist.
        data["dataset"] = ds
        data["dataset_tier"] = int(cfg["dataset_tier"])
        data["verified_at"] = datetime.now(UTC).isoformat()
        data["counts"] = {"non_violent": nv, "violent": v, "total": len(rows)}
        write_json(manifest_path, data)
        summary[ds] = {
            "total": len(rows),
            "non_violent": nv,
            "violent": v,
            "missing": missing,
            "sha256_mismatches": mismatches,
            "tier": int(cfg["dataset_tier"]),
            "archive_sha256": data.get("sha256"),
        }
        print(
            f"[OK] {ds}: {len(rows)} clips (NV={nv}, V={v}), 0 missing, 0 SHA-256 mismatches",
            flush=True,
        )
    return summary


def _download_resumable(
    url: str,
    dest: Path,
    expected_size: int,
    expected_md5: str | None = None,
    max_retries: int = 5,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if (
        dest.exists()
        and dest.stat().st_size == expected_size
        and (expected_md5 is None or file_digest(dest, "md5") == expected_md5)
    ):
        print(f"  [cached] {dest.name} ({expected_size / 1e6:.1f} MB)", flush=True)
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, max_retries + 1):
        try:
            existing = part.stat().st_size if part.exists() else 0
            if existing > expected_size:
                part.unlink()
                existing = 0
            headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
            with requests.get(
                url, headers=headers, stream=True, timeout=(20, 120)
            ) as r:
                if r.status_code == 416:
                    existing = 0
                elif r.status_code not in (200, 206):
                    raise requests.HTTPError(f"HTTP {r.status_code} for {url}")
                mode = "ab" if (existing > 0 and r.status_code == 206) else "wb"
                written = existing if mode == "ab" else 0
                next_report = ((written // (50 * 1024 * 1024)) + 1) * 50 * 1024 * 1024
                with part.open(mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            written += len(chunk)
                            if written >= next_report:
                                pct = 100.0 * written / max(1, expected_size)
                                print(
                                    f"    [dl] {dest.name}: {written / 1e6:.1f}/{expected_size / 1e6:.1f} MB ({pct:.0f}%)",
                                    flush=True,
                                )
                                next_report += 50 * 1024 * 1024
            if part.stat().st_size != expected_size:
                raise OSError(
                    f"Size mismatch for {dest.name}: {part.stat().st_size} != {expected_size}"
                )
            if expected_md5 is not None:
                actual_md5 = file_digest(part, "md5")
                if actual_md5 != expected_md5:
                    part.unlink(missing_ok=True)
                    raise ValueError(
                        f"MD5 mismatch for {dest.name}: {actual_md5} != {expected_md5}"
                    )
            part.replace(dest)
            print(f"  [done] {dest.name} ({expected_size / 1e6:.1f} MB, md5 ok)", flush=True)
            return dest
        except Exception as exc:
            print(
                f"  [retry {attempt}/{max_retries}] {dest.name}: {exc}",
                flush=True,
            )
            if attempt == max_retries:
                raise
            time.sleep(min(20, 3 * attempt))
    raise RuntimeError(f"Unreachable download failure for {dest.name}")


def fetch_rwf2000(source: str = "hf", workers: int = 3) -> dict[str, Any]:
    """Download RWF-2000 (HF fast mirror or Zenodo 15687512), verify counts & split parity headless."""
    cfg = load_dataset_cfg("rwf2000")
    assert int(cfg["dataset_tier"]) == 2
    incoming = INCOMING_DIR / "rwf2000"
    incoming.mkdir(parents=True, exist_ok=True)
    raw_dir = RAW_DIR / "rwf2000"
    parts_meta: list[dict[str, Any]] = []
    source_url = ""
    verification_label = ""
    archive_sha: str | None = None

    existing_clips = (
        [p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
        if raw_dir.exists()
        else []
    )
    if len(existing_clips) != 2000:
        if source == "hf":
            from huggingface_hub import hf_hub_download

            repo_id = cfg["source"]["hf_mirror_repo"]
            filename = cfg["source"]["hf_mirror_file"]
            source_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{filename}"
            verification_label = (
                f"HuggingFace mirror {repo_id}/{filename} + ZIP CRC + local SHA-256 "
                "(headless metrics-only)"
            )
            local_zip = incoming / filename
            if local_zip.exists() and local_zip.stat().st_size > 1_000_000_000:
                zip_path = local_zip
                print(
                    f"[RWF-2000] Found local archive {zip_path.name} ({zip_path.stat().st_size / 1e9:.2f} GB); skipping download.",
                    flush=True,
                )
            else:
                print(f"[RWF-2000] Downloading {repo_id}/{filename} via hf_hub_download ...", flush=True)
                zip_str = hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    repo_type="dataset",
                    local_dir=str(incoming),
                )
                zip_path = Path(zip_str)
            archive_sha = file_digest(zip_path, "sha256")
            print(
                f"[RWF-2000] Archive ready ({zip_path.stat().st_size / 1e9:.2f} GB, sha256={archive_sha[:16]}...). Checking ZIP ...",
                flush=True,
            )
            with zipfile.ZipFile(zip_path) as z:
                bad = z.testzip()
                if bad is not None:
                    raise ValueError(f"Corrupt entry in {zip_path.name}: {bad}")
                raw_dir.mkdir(parents=True, exist_ok=True)
                print(f"[RWF-2000] Extracting {zip_path.name} headless -> {raw_dir} ...", flush=True)
                z.extractall(raw_dir)
        elif source == "zenodo":
            api_url = cfg["source"]["api_url"]
            source_url = cfg["source"]["url"]
            verification_label = "Zenodo 15687512 per-part MD5 + local SHA-256 (headless metrics-only)"
            r = requests.get(api_url, timeout=30)
            r.raise_for_status()
            rec = r.json()
            files = sorted(rec["files"], key=lambda f: f["key"])
            total_gb = sum(int(f["size"]) for f in files) / (1024**3)
            print(f"[RWF-2000] Zenodo 15687512: {len(files)} parts, {total_gb:.2f} GiB", flush=True)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {}
                for f in files:
                    key = f["key"]
                    size = int(f["size"])
                    md5 = f["checksum"].removeprefix("md5:").lower()
                    url = f["links"]["self"]
                    futs[pool.submit(_download_resumable, url, incoming / key, size, md5)] = key
                for fut in as_completed(futs):
                    fut.result()
            parts_meta = [
                {"key": f["key"], "size": int(f["size"]), "md5": f["checksum"]}
                for f in files
            ]
            seven_zip = find_7z()
            first_part = incoming / files[0]["key"]
            raw_dir.mkdir(parents=True, exist_ok=True)
            print(f"[RWF-2000] Extracting {first_part.name} via {seven_zip} ...", flush=True)
            subprocess.run(
                [seven_zip, "x", "-y", str(first_part), f"-o{raw_dir}"],
                check=True,
            )
        else:
            raise ValueError(f"Unsupported RWF-2000 source: {source}")
    else:
        source_url = cfg["source"]["url"]
        verification_label = "Local extracted archive re-indexed with SHA-256 (headless metrics-only)"
        print("[RWF-2000] Found 2000 extracted clips locally; re-indexing manifest.", flush=True)

    clips = sorted(
        p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    rows: list[dict[str, Any]] = []
    for p in clips:
        rel_sub = p.relative_to(raw_dir).as_posix()
        parts_low = [s.lower() for s in p.relative_to(raw_dir).parts[:-1]]
        if any(s == "train" for s in parts_low):
            official_split = "train"
        elif any(s in ("val", "test") for s in parts_low):
            official_split = "test"
        else:
            raise ValueError(f"Cannot infer RWF-2000 official split from path: {rel_sub}")
        if any(s in ("fight", "violence", "violent") for s in parts_low):
            label = 1
        elif any(s in ("nonfight", "noviolence", "non-violent", "non_fight") for s in parts_low):
            label = 0
        else:
            raise ValueError(f"Cannot infer RWF-2000 label from path: {rel_sub}")
        rel_path = f"rwf2000/{rel_sub}"
        sha = file_digest(p, "sha256")
        rows.append(
            {
                "dataset": "rwf2000",
                "rel_path": rel_path,
                "label": label,
                "groups": [],
                "official_split": official_split,
                "sha256": sha,
                "video_id": make_video_id(rel_path, sha),
            }
        )

    nv = sum(r["label"] == 0 for r in rows)
    v = sum(r["label"] == 1 for r in rows)
    tr = sum(r["official_split"] == "train" for r in rows)
    te = sum(r["official_split"] == "test" for r in rows)
    if (len(rows), nv, v, tr, te) != (2000, 1000, 1000, 1600, 400):
        raise ValueError(
            f"RWF-2000 unexpected counts: total={len(rows)}, NV={nv}, V={v}, train={tr}, test={te}"
        )

    manifest: dict[str, Any] = {
        "dataset": "rwf2000",
        "dataset_tier": 2,
        "url": source_url,
        "verification": verification_label,
        "provenance_note": cfg["source"]["provenance_note"],
        "verified_at": datetime.now(UTC).isoformat(),
        "counts": {"total": len(rows), "non_violent": nv, "violent": v, "train": tr, "test": te},
        "rows": rows,
    }
    if archive_sha is not None:
        manifest["archive_sha256"] = archive_sha
    if parts_meta:
        manifest["parts"] = parts_meta
    write_json(MANIFESTS_DIR / "rwf2000.json", manifest)
    print(
        f"[OK] rwf2000: {len(rows)} clips (NV={nv}, V={v}; official train={tr}, test={te})",
        flush=True,
    )
    return manifest["counts"]


def fetch_hockey(stall_timeout_sec: int = 120, max_wait_sec: int = 900) -> dict[str, Any]:
    """Download HockeyFights.zip via Academic Torrents (libtorrent), verify & extract headless."""
    import libtorrent as lt

    cfg = load_dataset_cfg("hockey")
    assert int(cfg["dataset_tier"]) == 3
    incoming = INCOMING_DIR / "hockey"
    incoming.mkdir(parents=True, exist_ok=True)
    raw_dir = RAW_DIR / "hockey"
    expected_size = int(cfg["source"]["archive_size_bytes"])
    zip_path = incoming / cfg["source"]["archive_name"]
    receipt_path = incoming / "receipt.json"

    existing_clips = (
        [p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
        if raw_dir.exists()
        else []
    )
    if len(existing_clips) != 1000:
        if not (zip_path.exists() and zip_path.stat().st_size == expected_size):
            torrent_path = incoming / "hockey.torrent"
            r = requests.get(cfg["source"]["torrent_url"], timeout=30)
            r.raise_for_status()
            torrent_path.write_bytes(r.content)

            ses = lt.session({"listen_interfaces": "0.0.0.0:6881,[::]:6881"})
            ses.add_dht_router("router.bittorrent.com", 6881)
            ses.add_dht_router("dht.transmissionbt.com", 6881)
            ses.add_dht_router("router.utorrent.com", 6881)
            ti = lt.torrent_info(str(torrent_path))
            handle = ses.add_torrent({"ti": ti, "save_path": str(incoming)})
            print(
                f"[Hockey] Starting torrent download ({expected_size / 1e6:.2f} MB) ...",
                flush=True,
            )

            start = time.time()
            last_progress_time = start
            last_done = 0
            last_log = 0.0
            while not handle.status().is_seeding:
                s = handle.status()
                now = time.time()
                if s.total_done > last_done:
                    last_done = s.total_done
                    last_progress_time = now
                if now - last_log >= 10.0:
                    last_log = now
                    pct = 100.0 * s.total_done / max(1, expected_size)
                    print(
                        f"  [torrent] {pct:5.1f}% | {s.total_done / 1e6:.1f}/{expected_size / 1e6:.1f} MB | "
                        f"rate={s.download_rate / 1e3:.0f} kB/s | peers={s.num_peers} seeds={s.num_seeds} | {s.state}",
                        flush=True,
                    )
                if now - last_progress_time > stall_timeout_sec:
                    err = (
                        f"Torrent stalled with 0 progress for {stall_timeout_sec}s "
                        f"(downloaded={s.total_done}/{expected_size} bytes, peers={s.num_peers}, seeds={s.num_seeds})"
                    )
                    write_json(
                        receipt_path,
                        {
                            "checked": datetime.now(UTC).isoformat(),
                            "source": cfg["source"]["torrent_url"],
                            "infohash": cfg["source"]["infohash"],
                            "status": "stalled",
                            "error": err,
                        },
                    )
                    raise TimeoutError(err)
                if now - start > max_wait_sec:
                    err = f"Torrent exceeded max_wait_sec={max_wait_sec}s"
                    write_json(
                        receipt_path,
                        {
                            "checked": datetime.now(UTC).isoformat(),
                            "source": cfg["source"]["torrent_url"],
                            "infohash": cfg["source"]["infohash"],
                            "status": "timeout",
                            "error": err,
                        },
                    )
                    raise TimeoutError(err)
                time.sleep(2.0)

            ses.remove_torrent(handle)
            print(f"[Hockey] Torrent completed: {zip_path}", flush=True)

        if not zip_path.exists() or zip_path.stat().st_size != expected_size:
            raise ValueError(
                f"HockeyFights.zip size mismatch: expected {expected_size}"
            )
        with zipfile.ZipFile(zip_path) as z:
            bad = z.testzip()
            if bad is not None:
                raise ValueError(f"Corrupt entry in HockeyFights.zip: {bad}")
            raw_dir.mkdir(parents=True, exist_ok=True)
            z.extractall(raw_dir)
        write_json(
            receipt_path,
            {
                "checked": datetime.now(UTC).isoformat(),
                "source": cfg["source"]["torrent_url"],
                "infohash": cfg["source"]["infohash"],
                "archive_sha256": file_digest(zip_path, "sha256"),
                "archive_size_bytes": zip_path.stat().st_size,
                "status": "verified_extracted",
            },
        )

    clips = sorted(
        p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )
    rows: list[dict[str, Any]] = []
    for p in clips:
        rel_sub = p.relative_to(raw_dir).as_posix()
        stem = p.stem.lower()
        if stem.startswith("fi"):
            label = 1
        elif stem.startswith("no"):
            label = 0
        else:
            raise ValueError(f"Cannot infer Hockey Fight label from filename: {rel_sub}")
        rel_path = f"hockey/{rel_sub}"
        sha = file_digest(p, "sha256")
        rows.append(
            {
                "dataset": "hockey",
                "rel_path": rel_path,
                "label": label,
                "groups": [],
                "official_split": "",
                "sha256": sha,
                "video_id": make_video_id(rel_path, sha),
            }
        )
    nv = sum(r["label"] == 0 for r in rows)
    v = sum(r["label"] == 1 for r in rows)
    if (len(rows), nv, v) != (1000, 500, 500):
        raise ValueError(f"Hockey Fight unexpected counts: total={len(rows)}, NV={nv}, V={v}")

    manifest = {
        "dataset": "hockey",
        "dataset_tier": 3,
        "url": cfg["source"]["torrent_url"],
        "infohash": cfg["source"]["infohash"],
        "archive_sha256": file_digest(zip_path, "sha256") if zip_path.exists() else None,
        "verification": "Academic Torrents piece-hash + ZIP CRC + local SHA-256 (headless metrics-only)",
        "provenance_note": cfg["source"]["provenance_note"],
        "verified_at": datetime.now(UTC).isoformat(),
        "counts": {"total": len(rows), "non_violent": nv, "violent": v},
        "rows": rows,
    }
    write_json(MANIFESTS_DIR / "hockey.json", manifest)
    print(f"[OK] hockey: {len(rows)} clips (NV={nv}, V={v})", flush=True)
    return manifest["counts"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 dataset verification & ingestion")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify-local", help="Verify bus, airtlab, scfd, vioperu SHA-256 manifests")
    p_rwf = sub.add_parser("fetch-rwf2000", help="Fetch RWF-2000 via HF mirror or Zenodo 15687512")
    p_rwf.add_argument("--source", choices=("hf", "zenodo"), default="hf")
    p_rwf.add_argument("--workers", type=int, default=3)
    p_hk = sub.add_parser("fetch-hockey", help="Fetch Hockey Fight via Academic Torrents")
    p_hk.add_argument("--stall-timeout", type=int, default=120)
    p_hk.add_argument("--max-wait", type=int, default=900)
    args = parser.parse_args()

    if args.cmd == "verify-local":
        verify_local()
    elif args.cmd == "fetch-rwf2000":
        fetch_rwf2000(source=args.source, workers=args.workers)
    elif args.cmd == "fetch-hockey":
        try:
            fetch_hockey(stall_timeout_sec=args.stall_timeout, max_wait_sec=args.max_wait)
        except TimeoutError as exc:
            print(f"[WARN] {exc}", file=sys.stderr)
            sys.exit(2)


if __name__ == "__main__":
    main()
