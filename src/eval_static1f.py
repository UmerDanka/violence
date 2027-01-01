"""Aggregate Static Single-Frame Shortcut Diagnostic (full clip vs. repeated middle frame)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .audit.common import read_json, write_json

DEFAULT_DATASETS = ("hockey", "bus", "rwf2000", "airtlab")


def aggregate_static1f(
    runs_root: Path,
    models: list[str],
    datasets: list[str] | None = None,
    fold: int = 0,
    output_path: Path | None = None,
) -> dict[str, Any]:
    ds_list = datasets or list(DEFAULT_DATASETS)
    rows = []
    for ds in ds_list:
        for m in models:
            full_s = read_json(runs_root / m / ds / f"fold_{fold}" / "summary.json")
            s1f_s = read_json(runs_root / f"{m}_static1f" / ds / f"fold_{fold}" / "summary.json")
            if not full_s or not s1f_s:
                continue
            full_f1 = float(full_s["test_metrics"]["macro_f1"])
            s1f_f1 = float(s1f_s["test_metrics"]["macro_f1"])
            full_auc = float(full_s["test_metrics"]["roc_auc"])
            s1f_auc = float(s1f_s["test_metrics"]["roc_auc"])
            rows.append(
                {
                    "dataset": ds,
                    "model": m,
                    "fold": fold,
                    "full_macro_f1": round(full_f1, 4),
                    "static1f_macro_f1": round(s1f_f1, 4),
                    "motion_gain_f1": round(full_f1 - s1f_f1, 4),
                    "full_roc_auc": round(full_auc, 4),
                    "static1f_roc_auc": round(s1f_auc, 4),
                    "motion_gain_auc": round(full_auc - s1f_auc, 4),
                }
            )
    payload = {"fold": fold, "comparisons": rows}
    out = output_path or (runs_root / "static1f_summary.json")
    write_json(out, payload)
    print(f"[static1f] Aggregated {len(rows)} pairs -> {out.as_posix()}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Static-1f shortcut diagnostics")
    parser.add_argument("--runs-root", default="results/runs")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    aggregate_static1f(
        Path(args.runs_root),
        models=args.models,
        datasets=args.datasets,
        fold=args.fold,
        output_path=Path(args.output) if args.output else None,
    )


if __name__ == "__main__":
    main()
