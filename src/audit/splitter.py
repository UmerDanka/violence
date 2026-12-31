"""Generate frozen 11-column rotating 60/20/20 grouped 5-fold CSVs & official split audits."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .common import (
    ALL_DATASETS,
    CACHE_DIR,
    DATA_DIR,
    DRAFTS_DIR,
    MANIFESTS_DIR,
    REPO_ROOT,
    SPLIT_COLUMNS,
    SPLITS_DIR,
    Components,
    acquired_datasets,
    file_digest,
    read_json,
    write_csv,
    write_json,
)

REVIEWS_PATH = DATA_DIR / "reviews.json"
BUS_EVENTS_PATH = DATA_DIR / "bus_events.csv"


def _assign_folds(rows: list[dict[str, Any]], n_splits: int = 5) -> dict[str, int]:
    groups = [r["cluster_id"] for r in rows]
    y = np.array([r["label"] for r in rows], dtype=int)
    if len(set(groups)) < n_splits:
        raise ValueError(f"Too few independent cluster groups ({len(set(groups))}) for {n_splits} folds")
    target = np.bincount(y, minlength=2) / n_splits
    best: tuple[float, list[np.ndarray]] | None = None
    for seed in range(42, 74):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        bins = [idx for _, idx in cv.split(y, y, groups)]
        counts = np.array([np.bincount(y[idx], minlength=2) for idx in bins])
        if counts.min() == 0:
            continue
        score = float(np.sum(((counts - target) / np.maximum(target, 1e-6)) ** 2))
        if best is None or score < best[0]:
            best = (score, bins)
    if best is None:
        raise ValueError("Unable to form stratified two-class grouped folds")
    return {rows[int(i)]["video_id"]: k for k, idx in enumerate(best[1]) for i in idx}


def _load_bus_events(rows: list[dict[str, Any]]) -> bool:
    if not BUS_EVENTS_PATH.exists():
        return False
    with BUS_EVENTS_PATH.open("r", encoding="utf-8-sig") as f:
        mapping = list(csv.DictReader(f))
    keys = {r["rel_path"]: r["event_id"].strip() for r in mapping}
    if (
        len(mapping) != len(rows)
        or set(keys) != {r["rel_path"] for r in rows}
        or not all(keys.values())
    ):
        return False
    for r in rows:
        r.setdefault("groups", []).append(keys[r["rel_path"]])
    return True


def run_splitter() -> dict[str, Any]:
    targets = acquired_datasets()
    rows: list[dict[str, Any]] = []
    for ds in targets:
        m = read_json(MANIFESTS_DIR / f"{ds}.json")
        if m:
            rows.extend(m["rows"])

    cand_data = read_json(CACHE_DIR / "audit_candidates.json", {"pairs": []})
    pairs = cand_data.get("pairs", [])
    decisions = read_json(REVIEWS_PATH, {})
    lookup = {r["video_id"]: r for r in rows}

    datasets_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        datasets_map[r["dataset"]].append(r)

    bus_ready = "bus" not in datasets_map or _load_bus_events(datasets_map["bus"])
    graph = Components(rows)

    pending_pri = Counter()
    pending_boundary = Counter()
    for p in pairs:
        if p["a"] not in lookup or p["b"] not in lookup:
            continue
        dec = decisions.get(p["id"], {}).get("decision")
        if dec == "same":
            graph.join(p["a"], p["b"])
        elif dec != "different" and p.get("priority"):
            dss = {lookup[p["a"]]["dataset"], lookup[p["b"]]["dataset"]}
            for d in dss:
                pending_pri[d] += 1
            if (
                len(dss) == 1
                and lookup[p["a"]].get("official_split")
                and lookup[p["b"]].get("official_split")
                and lookup[p["a"]]["official_split"] != lookup[p["b"]]["official_split"]
            ):
                pending_boundary[next(iter(dss))] += 1

    members: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        r["cluster_id"] = graph.root(r["video_id"])
        members[r["cluster_id"]].add(r["dataset"])

    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "schema": list(SPLIT_COLUMNS),
        "datasets": {},
        "missing_datasets": sorted(set(ALL_DATASETS) - set(targets)),
    }

    for ds in sorted(datasets_map.keys()):
        clips = datasets_map[ds]
        blockers = []
        if pending_pri[ds] > 0:
            blockers.append(f"Priority pairs pending manual review: {pending_pri[ds]}")
        if ds == "bus" and not bus_ready:
            blockers.append("Missing verified multi-camera event_id map (data/bus_events.csv)")

        grouped_folds = _assign_folds(clips, n_splits=5)
        official_info: dict[str, Any] = {}
        official_folds: dict[str, int] | None = None

        if ds in ("bus", "rwf2000"):
            tr = [r for r in clips if r.get("official_split") == "train"]
            te = [r for r in clips if r.get("official_split") == "test"]
            if tr and te and len(tr) + len(te) == len(clips):
                seen = {r["cluster_id"] for r in tr}
                leaked = [r for r in te if r["cluster_id"] in seen]
                official_info = {
                    "train_clips": len(tr),
                    "test_clips": len(te),
                    "confirmed_shared_clusters": len({r["cluster_id"] for r in leaked}),
                    "confirmed_affected_test_clips": len(leaked),
                    "confirmed_leakage_fraction": round(len(leaked) / len(te), 4),
                    "unresolved_cross_split_priority_pairs": pending_boundary[ds],
                    "provisional": bool(blockers),
                }
                official_folds = {k: v + 1 for k, v in _assign_folds(tr, 4).items()} | {
                    r["video_id"]: 0 for r in te
                }

        out_dir = DRAFTS_DIR if blockers else SPLITS_DIR
        files_out: dict[str, Any] = {}
        grouped_path = out_dir / f"{ds}.csv"
        write_csv(
            grouped_path,
            [r | {"fold": grouped_folds[r["video_id"]]} for r in clips],
            SPLIT_COLUMNS,
        )
        files_out["grouped"] = {
            "path": grouped_path.resolve().relative_to(REPO_ROOT).as_posix(),
            "sha256": file_digest(grouped_path),
            "frozen": not bool(blockers),
        }

        if official_folds is not None:
            off_path = out_dir / f"{ds}_official.csv"
            write_csv(
                off_path,
                [r | {"fold": official_folds[r["video_id"]]} for r in clips],
                SPLIT_COLUMNS,
            )
            files_out["official"] = {
                "path": off_path.resolve().relative_to(REPO_ROOT).as_posix(),
                "sha256": file_digest(off_path),
                "frozen": not bool(blockers),
            }

        fold_counts = []
        for k in range(5):
            sub = [r for r in clips if grouped_folds[r["video_id"]] == k]
            fold_counts.append([sum(r["label"] == 0 for r in sub), sum(r["label"] == 1 for r in sub)])

        report["datasets"][ds] = {
            "clips": len(clips),
            "unique_sha256": len({r["sha256"] for r in clips}),
            "clusters": len({r["cluster_id"] for r in clips}),
            "folds_nv_v": fold_counts,
            "blockers": blockers,
            "official_split_audit": official_info,
            "files": files_out,
        }
        status = "FROZEN" if not blockers else f"DRAFT ({'; '.join(blockers)})"
        print(f"[split] {ds}: {len(clips)} clips, {len({r['cluster_id'] for r in clips})} clusters -> {status}", flush=True)

    # Cross-dataset exclusion CSV for zero-shot evaluation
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
        SPLITS_DIR / "cross_dataset_exclude.csv",
        exclusions,
        ["source", "target", "video_id", "cluster_id"],
    )
    report["cross_dataset_exclusions"] = len(exclusions)
    write_json(SPLITS_DIR / "split_report.json", report)
    return report


def main() -> None:
    run_splitter()


if __name__ == "__main__":
    main()
