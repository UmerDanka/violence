"""Polite downloader & verifier for VID (2024) on Harvard Dataverse (doi:10.7910/DVN/N4LNZD).

Harvard Dataverse is temporarily offline during the Dec 22, 2026 cybersecurity recess.
Run `--check` periodically and `--download` once restored (expected week of Jan 4, 2027).
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

from .common import INCOMING_DIR, file_digest, load_dataset_cfg, write_json

DOI = "doi:10.7910/DVN/N4LNZD"
API_URL = "https://dataverse.harvard.edu/api/datasets/:persistentId/versions/2.0"
HEADERS = {"User-Agent": "q1-violence-benchmark-auditor/1.0 (academic research)"}


def check_dataverse() -> dict[str, Any]:
    """Query Harvard Dataverse API politely and write a receipt."""
    incoming = INCOMING_DIR / "vid"
    incoming.mkdir(parents=True, exist_ok=True)
    receipt: dict[str, Any] = {
        "checked_at": datetime.now(UTC).isoformat(),
        "doi": DOI,
        "api_url": API_URL,
        "status": "unknown",
        "files": [],
    }
    try:
        r = requests.get(
            API_URL, params={"persistentId": DOI}, headers=HEADERS, timeout=(10, 30)
        )
        receipt["http_status"] = r.status_code
        receipt["final_url"] = r.url
        host = urlparse(r.url).hostname or ""
        if r.status_code in (429, 503):
            receipt["status"] = f"temporarily_unavailable_http_{r.status_code}"
            receipt["error"] = f"Harvard Dataverse returned HTTP {r.status_code}."
        elif host != "dataverse.harvard.edu":
            receipt["status"] = "redirected_maintenance"
            receipt["error"] = f"Redirected to non-API host: {host}"
        else:
            r.raise_for_status()
            payload = r.json()["data"]
            receipt["version"] = (
                f"{payload.get('versionNumber')}.{payload.get('versionMinorNumber')}"
            )
            receipt["version_state"] = payload.get("versionState")
            files = []
            for entry in payload.get("files", []):
                df = entry["dataFile"]
                files.append(
                    {
                        "id": int(df["id"]),
                        "filename": df["filename"],
                        "filesize": int(df.get("filesize", 0)),
                        "checksum": df.get("checksum", {}),
                        "restricted": bool(entry.get("restricted", False)),
                    }
                )
            receipt["files"] = files
            receipt["status"] = "online_ready"
    except (requests.RequestException, ValueError, KeyError, OSError) as exc:
        receipt["status"] = "error"
        receipt["error"] = str(exc)

    write_json(incoming / "receipt.json", receipt)
    print(f"[VID 2024] status={receipt['status']} files={len(receipt['files'])}", flush=True)
    if receipt.get("error"):
        print(f"  detail: {receipt['error']}", flush=True)
    return receipt


def download_vid() -> dict[str, Any]:
    """Download public archive files once Dataverse is online and verify checksums."""
    cfg = load_dataset_cfg("vid")
    assert int(cfg["dataset_tier"]) == 1
    receipt = check_dataverse()
    if receipt["status"] != "online_ready":
        print(
            "[VID 2024] Dataverse is not online yet. Re-run during week of Jan 4, 2027.",
            flush=True,
        )
        return receipt

    incoming = INCOMING_DIR / "vid"
    downloaded = []
    for f in receipt["files"]:
        if f["restricted"]:
            continue
        name = f["filename"]
        if not name.lower().endswith((".zip", ".rar", ".7z", ".tar.gz", ".tar")):
            continue
        dest = incoming / name
        part = Path(str(dest) + ".part")
        url = f"https://dataverse.harvard.edu/api/access/datafile/{f['id']}"
        csum = f.get("checksum", {})
        scheme = str(csum.get("type", "")).replace("-", "").lower()
        expected = str(csum.get("value", "")).lower()

        if dest.exists() and scheme and file_digest(dest, scheme) == expected:
            print(f"  [cached] {name}", flush=True)
        else:
            with requests.get(url, headers=HEADERS, stream=True, timeout=(20, 120)) as r:
                r.raise_for_status()
                with part.open("wb") as out:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            out.write(chunk)
            if scheme and expected:
                actual = file_digest(part, scheme)
                if actual != expected:
                    part.unlink(missing_ok=True)
                    raise ValueError(f"Checksum mismatch for {name}: {actual} != {expected}")
            part.replace(dest)
            print(f"  [done] {name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        downloaded.append(
            {"filename": name, "sha256": file_digest(dest, "sha256"), "size": dest.stat().st_size}
        )

    receipt["downloaded"] = downloaded
    receipt["expected_clips_paper"] = int(cfg["expected_clips"])
    receipt["note"] = (
        "Verify extracted clip count against paper (3,020 clips: 1,510 V / 1,510 NV) "
        "vs DataCite metadata (3,000), then run ffprobe_h264 + dedup + splitter."
    )
    write_json(incoming / "receipt.json", receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description="VID (2024) Harvard Dataverse tool")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Check Dataverse availability only")
    group.add_argument("--download", action="store_true", help="Download when online")
    args = parser.parse_args()
    if args.check:
        check_dataverse()
    else:
        download_vid()


if __name__ == "__main__":
    main()
