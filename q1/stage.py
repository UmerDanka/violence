"""Retry first-party sources without promoting unverified data into the audit."""

from datetime import UTC, datetime
from urllib.parse import urlparse
from zipfile import BadZipFile, ZipFile

import requests

from .common import DATA, SOURCES, digest, save

VID_API = "https://dataverse.harvard.edu/api/datasets/:persistentId/versions/2.0"
DOI = "doi:10.7910/DVN/N4LNZD"


def transfer(url, path, checksum=None):
    # Only the documented university hosts can supply an original archive.
    if path.exists():
        if checksum:
            if digest(path, checksum[0]) != checksum[1]:
                raise ValueError(f"Changed file: {path}")
        else:
            with ZipFile(path) as z:
                if z.testzip() is not None:
                    raise ValueError("Corrupt ZIP")
        return digest(path)
    part = path.with_suffix(path.suffix + ".partial")
    with requests.get(
        url, timeout=(10, 90), stream=True, allow_redirects=bool(checksum)
    ) as r:
        r.raise_for_status()
        if r.status_code != 200 or "html" in r.headers.get("Content-Type", "").lower():
            raise ValueError(f"Endpoint did not return a file (HTTP {r.status_code})")
        with part.open("wb") as f:
            for block in r.iter_content(1024**2):
                f.write(block)
    if checksum:
        if digest(part, checksum[0]) != checksum[1]:
            raise ValueError("Dataverse checksum mismatch")
    else:
        with ZipFile(part) as z:
            if z.testzip() is not None:
                raise ValueError("Corrupt ZIP")
    sha = digest(part)
    part.replace(path)
    return sha


def vid_inventory():
    r = requests.get(VID_API, params={"persistentId": DOI}, timeout=(10, 30))
    if urlparse(r.url).hostname != "dataverse.harvard.edu":
        raise ValueError("Dataverse redirected to its service status page")
    r.raise_for_status()
    release = r.json()["data"]
    if (
        release["datasetPersistentId"].lower() != DOI.lower()
        or release["versionState"] != "RELEASED"
        or (release["versionNumber"], release["versionMinorNumber"]) != (2, 0)
    ):
        raise ValueError("Unexpected Dataverse version")
    return release["files"]


def stage(ds):
    if ds not in {"vid", "hockey", "ubi"}:
        raise ValueError("No verified staging route")
    folder = DATA / "incoming" / ds
    folder.mkdir(parents=True, exist_ok=True)
    report = {
        "checked": datetime.now(UTC).isoformat(),
        "source": SOURCES[ds]["source"],
        "files": [],
    }
    try:
        if ds == "vid":
            files = vid_inventory()
            save(folder / "inventory.json", files)
            for rec in files:
                file = rec["dataFile"]
                if rec.get("restricted", True) or file.get("embargo"):
                    continue
                # Preserve author archives for review. Never guess labels from filenames.
                if (
                    not file["filename"]
                    .lower()
                    .endswith((".zip", ".rar", ".7z", ".tar.gz"))
                ):
                    continue
                scheme = file["checksum"]["type"].replace("-", "").lower()
                if scheme not in ("md5", "sha1", "sha256", "sha512"):
                    raise ValueError("Unknown checksum")
                file_id = int(file["id"])
                url = f"https://dataverse.harvard.edu/api/access/datafile/{file_id}"
                sha = transfer(
                    url,
                    folder / str(file_id),
                    (scheme, file["checksum"]["value"].lower()),
                )
                report["files"].append(
                    {"url": url, "name": file["filename"], "sha256": sha}
                )
        else:
            url = SOURCES[ds]["archive"]
            name = url.rsplit("/", 1)[-1]
            sha = transfer(url, folder / name)
            report["files"].append({"url": url, "name": name, "sha256": sha})
    except (requests.RequestException, ValueError, KeyError, OSError, BadZipFile) as e:
        report["error"] = str(e)
    save(folder / "receipt.json", report)
    print(
        ds,
        report.get(
            "error", f"{len(report['files'])} files staged for provenance review"
        ),
        flush=True,
    )
    return report
