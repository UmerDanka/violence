"""Import only pinned author releases. Verify every byte before indexing."""

import hashlib
import re
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import requests

from .common import DATA, SOURCES, digest, media, read, save, verify_inventory


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".part")
    with requests.get(url, stream=True, timeout=(15, 120)) as r:
        r.raise_for_status()
        if r.status_code != 200:
            raise ValueError(f"Incomplete response {r.status_code}")
        with temp.open("wb") as f:
            for chunk in r.iter_content(1024**2):
                f.write(chunk)
    temp.replace(dest)


def scfd_sources(text):
    sources = defaultdict(list)
    for line in text.splitlines():
        if line.startswith("https://"):
            current = line.strip().split("v=")[1]
        elif m := re.match(r"((?:no)?fi\d+):", line):
            sources[m[1]].append(current)
        elif m := re.match(r"nofi(\d+) - nofi(\d+) : (\w+)", line):
            for i in range(int(m[1]), int(m[2]) + 1):
                sources[f"nofi{i:03}"].append(m[3])
        elif line.strip():
            raise ValueError(line)
    return sources


def bus_splits(z):
    mapping = {}
    for f in z.namelist():
        if f.endswith(".txt"):
            split = (
                "train"
                if "train" in f.lower()
                else "test"
                if "test" in f.lower()
                else None
            )
            if not split:
                raise ValueError(f)
            for line in z.read(f).decode("utf-8-sig").splitlines():
                key = Path(line.strip().split()[0]).stem
                if key in mapping:
                    raise ValueError(key)
                mapping[key] = split
    if len(mapping) != 1400 or len(set(mapping.values())) != 2:
        raise ValueError("Unexpected Bus split")
    return mapping


def describe(ds, name, meta):
    p = Path(name)
    folders = p.parts[:-1]
    groups = []
    split = ""
    if ds == "airtlab":
        _, label, cam = folders
        if cam not in ("cam1", "cam2"):
            raise ValueError(name)
        y = {"violent": 1, "non-violent": 0}[label]
        groups = [label + "/" + p.stem]
    elif ds == "scfd":
        y = {"fight": 1, "noFight": 0}[p.parent.name]
        groups = meta[p.stem]
        if not groups:
            raise ValueError(name)
    elif ds == "vioperu":
        if folders == ("false_positives_validation",):
            return
        split, label = folders
        y = {"Fight": 1, "NonFight": 0}[label]
    elif ds == "bus":
        y = {"Violence": 1, "NoViolence": 0}[p.parent.name]
        split = meta[p.stem]
    else:
        raise ValueError(ds)
    return {
        "dataset": ds,
        "rel_path": f"{ds}/{name}",
        "label": y,
        "groups": groups,
        "official_split": split,
    }


def github_tree(repo, rev):
    url = f"https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1"
    r = requests.get(url, timeout=45)
    r.raise_for_status()
    tree = r.json()
    if tree["sha"] != rev or tree["truncated"]:
        raise ValueError("Unexpected Git tree")
    return {e["path"]: e["sha"] for e in tree["tree"] if e["type"] == "blob"}


def fetch(ds):
    cfg = SOURCES[ds]
    if "blocked" in cfg:
        raise ValueError(cfg["blocked"])
    archive = DATA / "incoming" / (ds + ".zip")
    index = DATA / "manifests" / (ds + ".json")
    if "revision" in cfg:
        rev = cfg["revision"]
        repo = cfg["source"].removeprefix("https://github.com/")
        url = f"https://codeload.github.com/{repo}/zip/{rev}"
    else:
        url = cfg["url"]
    if not archive.exists():
        download(url, archive)
    sha = digest(archive)
    prior = read(index)
    if prior and prior["sha256"] != sha:
        raise ValueError(
            "Archive changed since ingestion. Inspect release before replacing the manifest."
        )
    with ZipFile(archive) as z:
        if "revision" in cfg:
            prefix = repo.split("/")[1] + "-" + rev + "/"
            tree = github_tree(repo, rev)
            names = [
                i.filename.removeprefix(prefix) for i in z.infolist() if not i.is_dir()
            ]
            if sorted(names) != sorted(tree):
                raise ValueError("Archive differs from pinned tree")
        else:
            if sha != cfg["sha256"] or digest(archive, "md5") != cfg["md5"]:
                raise ValueError("Zenodo checksum mismatch")
            prefix = ""
            names = z.namelist()

        def unpack(name):
            b = z.read(prefix + name)
            if (
                prefix
                and hashlib.sha1(f"blob {len(b)}\0".encode() + b).hexdigest()
                != tree[name]
            ):
                raise ValueError(f"Git blob mismatch for {name}")
            return b

        meta = (
            scfd_sources(unpack("videos.txt").decode("utf-8-sig"))
            if ds == "scfd"
            else bus_splits(z)
            if ds == "bus"
            else {}
        )
        rows = []
        for name in sorted(names):
            if not name.lower().endswith((".avi", ".mp4")):
                continue
            row = describe(ds, name, meta)
            if not row:
                continue
            content = unpack(name)
            out = media(row)
            out.parent.mkdir(parents=True, exist_ok=True)
            row["sha256"] = hashlib.sha256(content).hexdigest()
            row["video_id"] = hashlib.sha256(
                (row["rel_path"] + row["sha256"]).encode()
            ).hexdigest()[:20]
            if out.exists():
                if digest(out) != row["sha256"]:
                    raise ValueError(f"Changed file {name}")
            else:
                out.write_bytes(content)
            rows.append(row)
        if [sum(r["label"] == y for r in rows) for y in (0, 1)] != cfg["counts"]:
            raise ValueError("Unexpected label counts")
        verify_inventory(ds, rows)
        save(
            index,
            {
                "url": url,
                "sha256": sha,
                "verification": "Git tree and blobs" if prefix else "Zenodo MD5",
                "rows": rows,
            },
        )
        print(ds, len(rows), sha, flush=True)
