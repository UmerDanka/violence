import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

DATA = Path("data")
SOURCES = json.loads(
    Path(__file__).with_name("sources.json").read_text(encoding="utf8")
)
ACTIVE = [k for k, v in SOURCES.items() if "blocked" not in v]


def verify_inventory(ds, rows):
    content = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(content).hexdigest() != SOURCES[ds]["inventory_sha256"]:
        raise ValueError(f"Unexpected {ds} file hashes, paths or annotations")


def digest(path, algorithm="sha256"):
    with path.open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else default


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf8", dir=path.parent, delete=False
    ) as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
    Path(f.name).replace(path)


def media(row):
    root = (DATA / "raw" / row["dataset"]).resolve()
    p = (DATA / "raw" / row["rel_path"]).resolve()
    if not p.is_relative_to(root):
        raise ValueError("Clip outside dataset")
    return p
