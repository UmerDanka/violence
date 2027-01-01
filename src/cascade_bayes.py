"""Rare-event Bayes PPV / FA_1k analysis & validation-tuned shared-decode cascade.

All escalation gates [tau_low, tau_high] are tuned STRICTLY on validation OOF predictions.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np

from .audit.common import write_json
from .metrics import compute_binary_metrics


def bayes_rare_event_metrics(
    sensitivity: float,
    specificity: float,
    prevalences: tuple[float, ...] = (0.01, 0.001),
) -> dict[str, dict[str, float]]:
    """Compute operational PPV and False Alarms per 1,000 clips (FA_1k) via Bayes' rule."""
    out: dict[str, dict[str, float]] = {}
    for pi in prevalences:
        tp = pi * sensitivity
        fp = (1.0 - pi) * (1.0 - specificity)
        ppv = tp / max(1e-12, tp + fp)
        fa_1k = fp * 1000.0
        out[f"pi_{pi:g}"] = {
            "prevalence": pi,
            "ppv": round(float(ppv), 5),
            "false_alarms_per_1k": round(float(fa_1k), 3),
        }
    return out


def _read_oof(path: Path) -> dict[str, tuple[int, float]]:
    out: dict[str, tuple[int, float]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out[r["video_id"]] = (int(r["label"]), float(r["prob"]))
    return out


def _align(
    stage1: dict[str, tuple[int, float]], stage2: dict[str, tuple[int, float]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = sorted(set(stage1) & set(stage2))
    if not ids:
        raise ValueError("No overlapping video_ids between Stage-1 and Stage-2 OOF files.")
    y = np.array([stage1[k][0] for k in ids], dtype=int)
    p1 = np.array([stage1[k][1] for k in ids], dtype=np.float64)
    p2 = np.array([stage2[k][1] for k in ids], dtype=np.float64)
    return y, p1, p2


def tune_cascade_gates(
    y_val: np.ndarray,
    p1_val: np.ndarray,
    p2_val: np.ndarray,
    max_f1_drop: float = 0.005,
) -> tuple[float, float]:
    """Tune [tau_low, tau_high] strictly on validation folds to minimize escalation.

    Finds the narrowest uncertainty band whose Macro-F1 stays within `max_f1_drop` of Stage-2.
    """
    s2_f1 = compute_binary_metrics(y_val, p2_val, 0.5)["macro_f1"]
    target_f1 = s2_f1 - max_f1_drop
    best: tuple[float, float, float] | None = None  # (esc_rate, tau_low, tau_high)
    lows = np.linspace(0.0, 0.5, 21)
    highs = np.linspace(0.5, 1.0, 21)
    for lo in lows:
        for hi in highs:
            if lo > hi:
                continue
            esc = (p1_val >= lo) & (p1_val <= hi)
            p_cas = np.where(esc, p2_val, p1_val)
            f1 = compute_binary_metrics(y_val, p_cas, 0.5)["macro_f1"]
            if f1 >= target_f1:
                esc_rate = float(esc.mean())
                if best is None or esc_rate < best[0]:
                    best = (esc_rate, float(lo), float(hi))
    if best is None:
        return 0.0, 1.0
    return round(best[1], 4), round(best[2], 4)


def run_cascade(
    stage1_val: Path,
    stage1_test: Path,
    stage2_val: Path,
    stage2_test: Path,
    max_f1_drop: float = 0.005,
    output_path: Path | None = None,
) -> dict[str, Any]:
    yv, p1v, p2v = _align(_read_oof(stage1_val), _read_oof(stage2_val))
    yt, p1t, p2t = _align(_read_oof(stage1_test), _read_oof(stage2_test))

    tau_low, tau_high = tune_cascade_gates(yv, p1v, p2v, max_f1_drop=max_f1_drop)
    esc_t = (p1t >= tau_low) & (p1t <= tau_high)
    p_cas_t = np.where(esc_t, p2t, p1t)

    m1 = compute_binary_metrics(yt, p1t, 0.5)
    m2 = compute_binary_metrics(yt, p2t, 0.5)
    mc = compute_binary_metrics(yt, p_cas_t, 0.5)

    report = {
        "tau_low": tau_low,
        "tau_high": tau_high,
        "max_f1_drop_val": max_f1_drop,
        "escalation_rate_test": round(float(esc_t.mean()), 4),
        "stage1_metrics": m1,
        "stage2_metrics": m2,
        "cascade_metrics": mc,
        "bayes_rare_event": {
            "stage1": bayes_rare_event_metrics(m1["sensitivity"], m1["specificity"]),
            "stage2": bayes_rare_event_metrics(m2["sensitivity"], m2["specificity"]),
            "cascade": bayes_rare_event_metrics(mc["sensitivity"], mc["specificity"]),
        },
    }
    if output_path is not None:
        write_json(output_path, report)
    print(
        f"[cascade] band=[{tau_low}, {tau_high}] esc={report['escalation_rate_test']:.1%} | "
        f"S1 F1={m1['macro_f1']:.4f} | S2 F1={m2['macro_f1']:.4f} | Cas F1={mc['macro_f1']:.4f}",
        flush=True,
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Shared-decode cascade & Bayes rare-event analysis")
    parser.add_argument("--stage1-val", required=True)
    parser.add_argument("--stage1-test", required=True)
    parser.add_argument("--stage2-val", required=True)
    parser.add_argument("--stage2-test", required=True)
    parser.add_argument("--max-f1-drop", type=float, default=0.005)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    run_cascade(
        Path(args.stage1_val),
        Path(args.stage1_test),
        Path(args.stage2_val),
        Path(args.stage2_test),
        max_f1_drop=args.max_f1_drop,
        output_path=Path(args.output) if args.output else None,
    )


if __name__ == "__main__":
    main()
