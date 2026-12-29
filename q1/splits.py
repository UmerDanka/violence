"""Generate deterministic per-dataset folds and source-specific transfer exclusions."""

import csv
from collections import Counter, defaultdict

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .audit import AUDIT, REVIEWS, Components
from .common import ACTIVE, DATA, SOURCES, digest, read, save

EVENTS = DATA / "bus_events.csv"
REPORT = DATA / "splits" / "report.json"
FIELDS = ["video_id", "rel_path", "label", "cluster_id", "fold", "official_split"]


def inputs():
    paths = [AUDIT, REVIEWS, EVENTS] + [
        DATA / "manifests" / (ds + ".json") for ds in ACTIVE
    ]
    return {p.name: digest(p) for p in paths if p.exists()}


def assign(rows, n=5):
    groups = [r["cluster_id"] for r in rows]
    y = np.array([r["label"] for r in rows])
    if len(set(groups)) < n:
        raise ValueError("Too few independent groups")
    # Choose a balanced layout using labels and sizes only, before any training.
    target = np.bincount(y, minlength=2) / n
    best = None
    for seed in range(42, 74):
        cv = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
        bins = [idx for _, idx in cv.split(y, y, groups)]
        counts = np.array([np.bincount(y[idx], minlength=2) for idx in bins])
        if counts.min() == 0:
            continue
        score = np.sum(((counts - target) / target) ** 2)
        if best is None or score < best[0]:
            best = score, bins
    if best is None:
        raise ValueError("Cannot form two-class folds")
    return {rows[i]["video_id"]: k for k, idx in enumerate(best[1]) for i in idx}


def layout(rows, official=False):
    stats = {}
    comparison = None
    if official:
        train = [r for r in rows if r["official_split"] == "train"]
        test = [r for r in rows if r["official_split"] == "test"]
        if not train or not test or len(train) + len(test) != len(rows):
            raise ValueError("Missing official labels")
        seen = {r["cluster_id"] for r in train}
        leaked = [r for r in test if r["cluster_id"] in seen]
        stats = {
            "train": len(train),
            "test": len(test),
            "shared_clusters": len({r["cluster_id"] for r in leaked}),
            "affected_test": len(leaked),
            "fraction": len(leaked) / len(test),
        }
        comparison = {k: v + 1 for k, v in assign(train, 4).items()} | {
            r["video_id"]: 0 for r in test
        }
        if not leaked:
            return comparison, stats, None
    return assign(rows), stats, comparison


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def events(rows):
    if not EVENTS.exists():
        return False
    with EVENTS.open(encoding="utf-8-sig") as f:
        mapping = list(csv.DictReader(f))
    keys = {r["rel_path"]: r["event_id"].strip() for r in mapping}
    if (
        len(mapping) != len(rows)
        or set(keys) != {r["rel_path"] for r in rows}
        or not all(keys.values())
    ):
        raise ValueError("Incomplete Bus event mapping")
    for r in rows:
        r["groups"].append(keys[r["rel_path"]])
    return True


def split():
    state = inputs()
    data = read(AUDIT)
    if not data:
        raise ValueError("Run audit first.")
    if {
        ds: read(DATA / "manifests" / (ds + ".json"))["sha256"]
        for ds in ACTIVE
        if (DATA / "manifests" / (ds + ".json")).exists()
    } != data["sources"]:
        raise ValueError("Re-run audit after acquisition")
    decisions = read(REVIEWS, {})
    rows = data["rows"]
    lookup = {r["video_id"]: r for r in rows}
    datasets = defaultdict(list)
    for r in rows:
        datasets[r["dataset"]].append(r)
    bus_ready = "bus" not in datasets or events(datasets["bus"])
    graph = Components(rows)
    pending = Counter()
    for p in data["pairs"]:
        decision = decisions.get(p["id"], {}).get("decision")
        if decision == "same":
            graph.join(p["a"], p["b"])
        elif decision != "different" and p["priority"]:
            pending.update({lookup[p[k]]["dataset"] for k in ("a", "b")})
    members = defaultdict(set)
    for r in rows:
        r["cluster_id"] = graph.root(r["video_id"])
        members[r["cluster_id"]].add(r["dataset"])
    report = {
        "inputs": state,
        "datasets": {},
        "missing": sorted(set(SOURCES) - set(datasets)),
    }
    for ds, clips in datasets.items():
        blockers = []
        if pending[ds]:
            blockers.append(f"Priority pairs pending review: {pending[ds]}")
        if ds == "bus" and not bus_ready:
            blockers.append("Missing verified multi-camera event IDs")
            write_csv(
                DATA / "drafts" / "bus_events_template.csv",
                clips,
                ["rel_path", "event_id"],
            )
        if ds == "ubi":
            continue
        main, leak, comparison = layout(clips, ds in ("bus", "rwf2000"))
        info = {
            "clips": len(clips),
            "unique_files": len({r["sha256"] for r in clips}),
            "clusters": len({r["cluster_id"] for r in clips}),
            "blockers": blockers,
            "official": leak,
            "files": {},
            "folds": [],
        }
        if leak:
            crossing = [
                p
                for p in data["pairs"]
                if p["priority"]
                and all(lookup[p[k]]["dataset"] == ds for k in ("a", "b"))
                and lookup[p["a"]]["official_split"] != lookup[p["b"]]["official_split"]
            ]
            leak["unresolved_cross_split_pairs"] = sum(
                p["id"] not in decisions for p in crossing
            )
            leak["provisional"] = bool(blockers)
        for k in range(5):
            fold = [r for r in clips if main[r["video_id"]] == k]
            info["folds"].append([sum(r["label"] == y for r in fold) for y in (0, 1)])
        for kind, folds in [("grouped", main), ("official", comparison)]:
            if folds is None:
                continue
            file = (
                DATA
                / ("drafts" if blockers else "splits")
                / (ds + ("_official" if kind == "official" else "") + ".csv")
            )
            write_csv(file, [r | {"fold": folds[r["video_id"]]} for r in clips], FIELDS)
            info["files"][kind] = {"path": file.as_posix(), "sha256": digest(file)}
        report["datasets"][ds] = info
        print(ds, info["clusters"], "groups", info["folds"], blockers or "ready")
    exclusions = [
        {
            "source": s,
            "target": r["dataset"],
            "video_id": r["video_id"],
            "cluster_id": r["cluster_id"],
        }
        for r in rows
        for s in sorted(members[r["cluster_id"]] - {r["dataset"]})
    ]
    write_csv(
        DATA / "splits" / "exclude.csv",
        exclusions,
        ["source", "target", "video_id", "cluster_id"],
    )
    report["excluded"] = len(exclusions)
    if state != inputs():
        raise ValueError("Inputs changed. Repeat split.")
    save(REPORT, report)
