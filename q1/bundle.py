"""Package a single approved dataset locally. Never publish these archives."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from .audit import AUDIT
from .common import DATA, digest, media, read
from .plan import load_rows
from .splits import REPORT, inputs


def bundle(ds):
    report = read(REPORT)
    info = report["datasets"][ds]
    spec = read(DATA / "jobs.json")
    spec["jobs"] = [job for job in spec["jobs"] if job["dataset"] == ds]
    if not spec["jobs"]:
        raise ValueError("No accepted jobs for " + ds)
    for job in spec["jobs"]:
        if info["files"][job["protocol"]]["sha256"] != job["split_sha256"]:
            raise ValueError("Rebuild jobs first")
    load_rows(ds, verify=True)
    archive = DATA / "private" / (ds + ".zip")
    archive.parent.mkdir(exist_ok=True)
    temp = archive.with_suffix(".part")
    manifest = DATA / "manifests" / (ds + ".json")
    rows = [r for r in read(AUDIT)["rows"] if r["dataset"] == ds]
    # Keep the frozen membership and the original audit digest. Omit private
    # notes, all other datasets, source archives and the candidate list.
    snapshot = json.dumps({"rows": rows}, sort_keys=True).encode()
    frozen = {
        "datasets": {ds: info},
        "parent_sha256": digest(REPORT),
        "inputs": {
            manifest.name: digest(manifest),
            AUDIT.name: hashlib.sha256(snapshot).hexdigest(),
        },
    }
    with ZipFile(temp, "w") as z:
        for p in [
            Path("train.py"),
            *Path("q1").glob("*.py"),
            Path("q1/sources.json"),
            Path("requirements.txt"),
            Path("requirements-train.txt"),
            manifest,
        ]:
            z.write(p)
        for file in info["files"].values():
            z.write(file["path"])
        z.writestr(AUDIT.as_posix(), snapshot)
        z.writestr(REPORT.as_posix(), json.dumps(frozen))
        z.writestr("data/jobs.json", json.dumps(spec))
        for row in rows:
            z.write(media(row), "data/raw/" + row["rel_path"])
    if inputs() != report["inputs"]:
        raise ValueError("Audit changed during packaging")
    temp.replace(archive)
    archive.with_suffix(".sha256").write_text(digest(archive) + "\n")
    print(archive, len(spec["jobs"]), "jobs. Private use only.")
