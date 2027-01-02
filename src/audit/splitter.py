"""Generate frozen 11-column rotating 60/20/20 grouped 5-fold CSVs & official split audits.

Supports calibrated headless adjudication via data/manifests/dedup_calibration.json
(produced from the ~60-pair stratified Tier-1 review in src.audit.calibrate).
"""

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
CALIBRATION_LABELS_PATH = DATA_DIR / "calibration_labels.json"
CALIBRATION_REPORT_PATH = MANIFESTS_DIR / "dedup_calibration.json"
BUS_EVENTS_PATH = DATA_DIR / "bus_events.csv"


def _assign_folds(rows: list[dict[str, Any]], n_splits: int = 5) -> dict[str, int]:
    groups = [r["cluster_id"] for r in rows]
    y = np.array([r["label"] for r in rows], dtype=int)
    if len(set(groups)) < n_splits:
        raise ValueError(
            f"Too few independent cluster groups ({len(set(groups))}) for {n_splits} folds"
        )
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
    reviews = read_json(REVIEWS_PATH, {})
    cal_labels = read_json(CALIBRATION_LABELS_PATH, {})
    cal_report = read_json(CALIBRATION_REPORT_PATH)
    tau_star: float | None = float(cal_report["tau_star"]) if cal_report else None

    lookup = {r["video_id"]: r for r in rows}
    datasets_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        datasets_map[r["dataset"]].append(r)

    bus_ready = "bus" not in datasets_map or _load_bus_events(datasets_map["bus"])
    graph = Components(rows)

    pending_pri = Counter()
    pending_boundary = Counter()
    zone_counts: dict[str, Counter[str]] = defaultdict(Counter)
    auto_linked_count = Counter()
    cal_linked_count = Counter()

    for p in pairs:
        if p["a"] not in lookup or p["b"] not in lookup:
            continue
        zone = p.get("zone", "review_candidate" if p.get("priority") else "background_only")
        dss = {lookup[p["a"]]["dataset"], lookup[p["b"]]["dataset"]}
        for d in dss:
            zone_counts[d][zone] += 1

        # Explicit human decision takes precedence (calibration labels or full reviews).
        dec = cal_labels.get(p["id"], {}).get("decision") or reviews.get(p["id"], {}).get("decision")
        if dec in ("duplicate", "same"):
            graph.join(p["a"], p["b"])
            continue
        if dec in ("same_scene", "different"):
            continue

        # Always auto-link ultra-high-precision exact/near-exact re-encode locks.
        if zone == "auto_link":
            graph.join(p["a"], p["b"])
            for d in dss:
                auto_linked_count[d] += 1
            continue

        # If calibrated threshold tau* exists, apply it deterministically & headlessly.
        if tau_star is not None:
            score = float(p.get("dup_score", 0.0))
            if score >= tau_star:
                graph.join(p["a"], p["b"])
                for d in dss:
                    cal_linked_count[d] += 1
            continue

        # Otherwise unresolved review candidates block freezing.
        if zone == "review_candidate" or (p.get("priority") and zone != "background_only"):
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
        "calibration_applied": tau_star is not None,
        "calibration_tau_star": tau_star,
        "datasets": {},
        "missing_datasets": sorted(set(ALL_DATASETS) - set(targets)),
    }

    for ds in sorted(datasets_map.keys()):
        clips = datasets_map[ds]
        blockers = []
        bus_event_status = None
        if pending_pri[ds] > 0:
            blockers.append(
                f"Review candidates pending (run `calibrate sample/review/fit`): {pending_pri[ds]}"
            )
        if ds == "bus":
            if bus_ready:
                bus_event_status = "verified_loaded"
            elif tau_star is not None:
                # Never fabricate unverified event IDs; document provenance gap cleanly.
                bus_event_status = "unavailable_in_official_zenodo_7044203"
            else:
                blockers.append("Missing verified multi-camera event_id map (data/bus_events.csv)")

        grouped_folds = _assign_folds(clips, n_splits=5)
        official_info: dict[str, Any] = {}
        official_folds: dict[str, int] | None = None

        if ds in ("bus", "rwf2000", "vioperu"):
            tr = [r for r in clips if r.get("official_split") == "train"]
            te = [r for r in clips if r.get("official_split") in ("test", "val")]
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
                # Two birds, one stone: when the official 80/20 split has ZERO leakage crossings
                # (Bus, VioPeru), embed untouched Official Test directly as fold 0 of the 5-fold CV.
                if len(leaked) == 0 and ds in ("bus", "vioperu"):
                    grouped_folds = dict(official_folds)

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
            "zones": {
                "auto_link": zone_counts[ds].get("auto_link", 0),
                "review_candidate": zone_counts[ds].get("review_candidate", 0),
                "background_only": zone_counts[ds].get("background_only", 0),
            },
            "auto_linked_pairs": auto_linked_count.get(ds, 0),
            "calibrated_linked_pairs": cal_linked_count.get(ds, 0),
            "blockers": blockers,
            "multi_camera_event_map_status": bus_event_status,
            "official_split_audit": official_info,
            "files": files_out,
        }
        status = "FROZEN" if not blockers else f"DRAFT ({'; '.join(blockers)})"
        print(
            f"[split] {ds}: {len(clips)} clips, {len({r['cluster_id'] for r in clips})} clusters | "
            f"auto={zone_counts[ds].get('auto_link', 0)} "
            f"rev={zone_counts[ds].get('review_candidate', 0)} "
            f"bg={zone_counts[ds].get('background_only', 0)} -> {status}",
            flush=True,
        )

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

    # Conservative cross-dataset sensitivity exclusion list (dup_score >= 0.55)
    conservative_rows: list[dict[str, Any]] = []
    seen_cons: set[tuple[str, str, str]] = set()
    for p in pairs:
        if not p.get("is_cross_dataset") or float(p.get("dup_score", 0.0)) < 0.55:
            continue
        if p["a"] not in lookup or p["b"] not in lookup:
            continue
        ra, rb = lookup[p["a"]], lookup[p["b"]]
        for src_ds, tgt_row in ((ra["dataset"], rb), (rb["dataset"], ra)):
            key = (src_ds, tgt_row["dataset"], tgt_row["video_id"])
            if key in seen_cons:
                continue
            seen_cons.add(key)
            conservative_rows.append(
                {
                    "source": src_ds,
                    "target": tgt_row["dataset"],
                    "video_id": tgt_row["video_id"],
                    "dup_score": p["dup_score"],
                }
            )
    write_csv(
        SPLITS_DIR / "cross_dataset_exclude_conservative.csv",
        conservative_rows,
        ["source", "target", "video_id", "dup_score"],
    )
    report["cross_dataset_exclusions_conservative_055"] = len(conservative_rows)
    write_json(SPLITS_DIR / "split_report.json", report)
    return report


def main() -> None:
    run_splitter()


if __name__ == "__main__":
    main()
