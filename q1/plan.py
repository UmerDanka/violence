"""Generate explicit run records without allocating an accelerator."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from .audit import AUDIT
from .common import DATA, digest, media, read, save, verify_inventory
from .splits import REPORT, inputs


def partitions(rows, test, val=None):
    val = (test + 1) % 5 if val is None else val
    if val == test or not (0 <= test < 5 and 0 <= val < 5):
        raise ValueError("Incorrect fold")
    result = {"train": [], "val": [], "test": []}
    for r in rows:
        k = int(r["fold"])
        result["test" if k == test else "val" if k == val else "train"].append(r)
    if not all(result.values()):
        raise ValueError("Empty partition")
    return result


def grid(train, geometry, budget):
    ratio = (
        median(r["width"] / r["height"] for r in train) if geometry == "ap_sar" else 1.0
    )
    return [32 * max(1, round(math.sqrt(budget * s) / 32)) for s in (ratio, 1 / ratio)]


def load_rows(ds, kind="grouped", verify=False):
    report = read(REPORT)
    if not report or report["inputs"] != inputs():
        raise ValueError("Stale audit or decisions. Rebuild splits.")
    info = report["datasets"][ds]
    if info["blockers"]:
        raise ValueError(info["blockers"])
    file = info["files"][kind]

    path = Path(file["path"])
    if digest(path) != file["sha256"]:
        raise ValueError("Edited split")
    lookup = {r["video_id"]: r for r in read(AUDIT)["rows"] if r["dataset"] == ds}
    if verify:
        original = read(DATA / "manifests" / (ds + ".json"))["rows"]
        verify_inventory(ds, original)
        if any(
            any(lookup[r["video_id"]][k] != v for k, v in r.items()) for r in original
        ):
            raise ValueError("Audit differs from pinned source inventory")
    with path.open() as f:
        split = list(csv.DictReader(f))
    if len(split) != len(lookup) or {r["video_id"] for r in split} != set(lookup):
        raise ValueError("Incomplete split")
    groups = defaultdict(set)
    result = []
    for record in split:
        r = lookup[record["video_id"]]
        if verify and digest(media(r)) != r["sha256"]:
            raise ValueError(r["rel_path"])
        fold = int(record["fold"])
        if not 0 <= fold < 5:
            raise ValueError("Invalid fold")
        if kind == "grouped" or fold != 0:
            groups[record["cluster_id"]].add(fold)
        result.append(r | {"fold": fold})
    if any(len(folds) > 1 for folds in groups.values()):
        raise ValueError("Cluster leakage")
    return result


def jobs(config):
    cfg = read(config)
    report = read(REPORT)
    if not report or report["inputs"] != inputs():
        raise ValueError("Run audit and split before planning jobs.")
    result = []
    for ds, info in report["datasets"].items():
        if info["blockers"]:
            continue
        for kind in info["files"]:
            rows = load_rows(ds, kind)
            rotations = (
                [(i, (i + 1) % 5, cfg["seed"]) for i in range(5)]
                if kind == "grouped"
                else [
                    (0, v, seed) for v in range(1, 5) for seed in cfg["official_seeds"]
                ]
            )
            if info["official"] and "official" not in info["files"]:
                rotations.extend(
                    (0, 1, seed)
                    for seed in cfg["official_seeds"]
                    if seed != cfg["seed"]
                )
            for test, val, seed in rotations:
                train = partitions(rows, test, val)["train"]
                for net in cfg["backbones"]:
                    ablate = (
                        ds in ("bus", "rwf2000")
                        and net.startswith("x3d")
                        and kind == "grouped"
                    )
                    for budget in cfg["budgets"] if ablate else cfg["budgets"][-1:]:
                        for geom in cfg["geometries"] if ablate else ["ap_sar"]:
                            size = grid(train, geom, budget)
                            result.append(
                                {
                                    "dataset": ds,
                                    "protocol": kind,
                                    "test": test,
                                    "val": val,
                                    "seed": seed,
                                    "model": net,
                                    "geometry": geom,
                                    "budget": budget,
                                    "size": size,
                                    "pixels": math.prod(size),
                                    "split_sha256": info["files"][kind]["sha256"],
                                }
                            )
    save(DATA / "jobs.json", {"config": cfg, "jobs": result})
    print(f"{len(result)} sequential single-device jobs prepared")
