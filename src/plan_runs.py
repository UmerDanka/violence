"""Generate deterministic SACF multi-GPU run queue (results/sacf_queue.json).

Supports the 6-dataset suite (excl. VID until Dataverse restores) and automatically expands
to 7 datasets when `--include-vid` is passed.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from typing import Any

from .audit.common import REPO_ROOT, write_json

WAVE1_MODELS = (
    "slowfast_r50",
    "videomamba_s",
    "mvitv2_s",
    "videomae_v2_s",
    "videomae_v2_b",
    "vjepa_2_1_b",
)
WAVE2_MODELS = ("video_swin_t", "internvideo_next_b")
WAVE3_MODEL = "vjepa_2_1_l"
DEFAULT_6_DATASETS = ("bus", "airtlab", "rwf2000", "scfd", "vioperu", "hockey")
ALL_7_DATASETS = ("bus", "airtlab", "vid", "rwf2000", "scfd", "vioperu", "hockey")


def build_sacf_queue(include_vid: bool = False) -> dict[str, Any]:
    datasets = list(ALL_7_DATASETS if include_vid else DEFAULT_6_DATASETS)
    jobs: list[dict[str, Any]] = []

    def _add(phase: str, model: str, dataset: str, fold: int, **extra: Any) -> None:
        job: dict[str, Any] = {
            "id": len(jobs),
            "phase": phase,
            "model": model,
            "dataset": dataset,
            "fold": fold,
            "split_mode": extra.get("split_mode", "grouped"),
            "seed": extra.get("seed", 42),
            "input_size": extra.get("input_size"),
            "static_1f": bool(extra.get("static_1f", False)),
            "output_dir": extra.get(
                "output_dir",
                f"results/runs/{model}/{dataset}/fold_{fold}",
            ),
        }
        jobs.append(job)

    # Wave 1: 6 core <=100M models x N datasets x 5 folds
    for m in WAVE1_MODELS:
        for ds in datasets:
            for k in range(5):
                _add("wave1", m, ds, k)

    # Wave 2: 2 extended <=100M models x N datasets x 5 folds
    for m in WAVE2_MODELS:
        for ds in datasets:
            for k in range(5):
                _add("wave2", m, ds, k)

    # E1: Official 80/20 side-by-side audit on RWF-2000 & Bus (4 train-val rotations)
    for m in WAVE1_MODELS + WAVE2_MODELS:
        for ds in ("rwf2000", "bus"):
            for k in range(4):
                _add(
                    "e1_official",
                    m,
                    ds,
                    k,
                    split_mode="official",
                    output_dir=f"results/runs/{m}/{ds}_official/fold_{k}",
                )

    # E3: Minimal matched resolution control (V-JEPA 2.1-B 224^2 on RWF-2000 only, 5 folds)
    for k in range(5):
        _add(
            "e3_res_control",
            "vjepa_2_1_b",
            "rwf2000",
            k,
            input_size=224,
            output_dir=f"results/runs/vjepa_2_1_b_224/rwf2000/fold_{k}",
        )

    # Optional Wave 3 ceiling: V-JEPA 2.1-L on anchor datasets (RWF-2000 + Bus)
    for ds in ("rwf2000", "bus"):
        for k in range(5):
            _add("wave3_ceiling", WAVE3_MODEL, ds, k)

    counts: dict[str, int] = {}
    for j in jobs:
        counts[j["phase"]] = counts.get(j["phase"], 0) + 1

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "include_vid": include_vid,
        "datasets": datasets,
        "total_jobs": len(jobs),
        "counts_by_phase": counts,
        "jobs": jobs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic SACF training queue")
    parser.add_argument("--include-vid", action="store_true")
    parser.add_argument("--output", default="results/sacf_queue.json")
    args = parser.parse_args()
    q = build_sacf_queue(include_vid=args.include_vid)
    out = REPO_ROOT / args.output
    write_json(out, q)
    print(
        f"[plan_runs] {q['total_jobs']} jobs ({len(q['datasets'])} datasets) "
        f"| phases={q['counts_by_phase']} -> {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
