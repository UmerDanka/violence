"""Content fingerprints and review candidates. No pixels are written."""

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations_with_replacement

import cv2
import numpy as np

from .common import ACTIVE, DATA, digest, media, read, save, verify_inventory

VERSION = "5x10-90:dct64:dh64:temporal64:v2"
AUDIT = DATA / "audit.json"
REVIEWS = DATA / "reviews.json"


def dct_hash(small):
    low = cv2.dct(small)[:8, :8]
    return int.from_bytes(np.packbits(low > np.median(low)).tobytes(), "big")


def hashes(gray, small):
    thumb = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return [
        dct_hash(small),
        int.from_bytes(np.packbits(thumb[:, 1:] > thumb[:, :-1]).tobytes(), "big"),
    ]


def inspect(row):
    path = media(row)
    if digest(path) != row["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    file = DATA / "features" / (row["sha256"] + ".json")
    cached = read(file)
    if cached and cached["version"] == VERSION:
        return row | cached
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if n < 5 or fps <= 0:
            raise ValueError(f"Invalid stream metadata: {path}")
        indices = np.rint(np.linspace(0.1, 0.9, 5) * (n - 1)).astype(int).tolist()
        samples = []
        motion = []
        previous = None
        for i in range(n):
            if not cap.grab():
                raise ValueError(f"Truncated video {path} at {i}/{n}")
            if i in indices:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Frame {i}: {path}")
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(
                    "float32"
                )
                samples.append(hashes(gray, small))
                if previous is not None:
                    motion.append(dct_hash(small - previous))
                previous = small
        h, w = frame.shape[:2]
        features = {
            "version": VERSION,
            "frames": n,
            "fps": fps,
            "width": w,
            "height": h,
            "indices": indices,
            "hashes": samples,
            "motion": motion,
        }
        save(file, features)
        return row | features
    finally:
        cap.release()


class Components:
    def __init__(self, rows):
        self.parent = {r["video_id"]: r["video_id"] for r in rows}
        seen = {}
        for r in rows:
            v = r["video_id"]
            for key in [r["sha256"], *((r["dataset"], g) for g in r["groups"])]:
                self.join(v, seen.setdefault(key, v))

    def root(self, v):
        while self.parent[v] != v:
            self.parent[v] = self.parent[self.parent[v]]
            v = self.parent[v]
        return v

    def join(self, a, b):
        a, b = sorted((self.root(a), self.root(b)))
        self.parent[b] = a


def pair_id(a, b):
    return "-".join(sorted((a, b)))


def match(rows, ph=8, dh=8, hits=3):
    # Distinct keyframes, same temporal order. Allow a one-sample offset.
    ids = [r["video_id"] for r in rows]
    base = Components(rows)
    sig = np.array([r["hashes"] for r in rows], dtype=np.uint64)
    pairs = {}
    for i, a in enumerate(ids[:-1]):
        for shift in (-1, 0, 1):
            x, y = max(shift, 0), max(-shift, 0)
            length = 5 - abs(shift)
            dist = np.bitwise_count(
                sig[i, x : x + length] ^ sig[i + 1 :, y : y + length]
            )
            within = (dist[:, :, 0] <= ph) & (dist[:, :, 1] <= dh)
            for j in np.flatnonzero(within.sum(axis=1) >= hits):
                b = ids[i + 1 + j]
                if base.root(a) == base.root(b):
                    continue
                key = pair_id(a, b)
                p, d = dist[j].mean(axis=0).round(1).tolist()
                count = int(within[j].sum())
                pair = {
                    "id": key,
                    "a": a,
                    "b": b,
                    "phash": p,
                    "dhash": d,
                    "hits": count,
                    "offset": shift,
                }
                old = pairs.get(key)
                if old is None or (-count, p + d) < (
                    -old["hits"],
                    old["phash"] + old["dhash"],
                ):
                    pairs[key] = pair
    lookup = {r["video_id"]: r for r in rows}
    for pair in pairs.values():
        a, b = lookup[pair["a"]], lookup[pair["b"]]
        shift = pair["offset"]
        deltas = [
            (u ^ v).bit_count()
            for u, v in zip(a["motion"][max(shift, 0) :], b["motion"][max(-shift, 0) :])
        ]
        pair["motion"] = round(sum(deltas) / len(deltas), 1)
        pair["priority"] = (
            a["dataset"] != b["dataset"]
            or pair["motion"] <= 20
            or max(pair["phash"], pair["dhash"]) <= 2
        )
    return sorted(
        pairs.values(),
        key=lambda p: (
            not p["priority"],
            p["motion"],
            -p["hits"],
            p["phash"] + p["dhash"],
            p["id"],
        ),
    )


def audit(workers=3):
    cv2.setNumThreads(1)
    rows = []
    sources = {}
    for ds in ACTIVE:
        manifest = read(DATA / "manifests" / (ds + ".json"))
        if not manifest:
            continue
        verify_inventory(ds, manifest["rows"])
        sources[ds] = manifest["sha256"]
        with ThreadPoolExecutor(workers) as pool:
            rows.extend(pool.map(inspect, manifest["rows"]))
        print(f"Verified and indexed {ds}", flush=True)
    if not rows:
        raise ValueError("Fetch at least one dataset first.")
    pairs = match(rows)
    counts = {
        a + "/" + b: 0 for a, b in combinations_with_replacement(sorted(sources), 2)
    }
    lookup = {r["video_id"]: r for r in rows}
    for pair in pairs:
        key = "/".join(sorted(lookup[pair[k]]["dataset"] for k in ("a", "b")))
        counts[key] += 1
    save(AUDIT, {"rows": rows, "pairs": pairs, "sources": sources, "counts": counts})
    print(len(rows), "clips,", len(pairs), "candidates", counts)
