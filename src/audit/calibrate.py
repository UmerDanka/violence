"""Stratified Tier-1 calibration workflow for low-burden, Q1-standard deduplication.

1. `sample`: Builds a deterministic ~60-pair stratified sample strictly from Tier-1 datasets
   (bus, airtlab, vid) covering auto_link, high_review, gray_zone, and hard_negative_bg.
2. `review`: Loopback-only Flask UI displaying 5-keyframe strips ONLY for Tier-1 pairs
   (enforces src.ethics.assert_tier1_visual_allowed on every request).
3. `fit`:    Computes Precision/Recall/FPR/FNR/F1/ROC-AUC/PR-AUC + 5-fold CV on the human
   ground truth and locks a leakage-averse dup_score threshold tau* in
   data/manifests/dedup_calibration.json for headless application across ALL datasets.
"""

from __future__ import annotations

import argparse
import math
import random
import secrets
from collections import Counter
from datetime import UTC, datetime
from threading import Lock
from typing import Any

import cv2
import numpy as np
from flask import Flask, Response, abort, redirect, render_template_string, request, send_file, url_for
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.ethics import TIER1_DATASETS, assert_tier1_visual_allowed

from .common import (
    CACHE_DIR,
    DATA_DIR,
    MANIFESTS_DIR,
    acquired_datasets,
    read_json,
    resolve_preferred_video,
    write_json,
)
from .dedup import decode_5_keyframes

CANDIDATES_PATH = CACHE_DIR / "audit_candidates.json"
SAMPLE_PATH = CACHE_DIR / "calibration_sample.json"
LABELS_PATH = DATA_DIR / "calibration_labels.json"
CALIBRATION_REPORT_PATH = MANIFESTS_DIR / "dedup_calibration.json"


def _load_clip_lookup() -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for ds in acquired_datasets():
        m = read_json(MANIFESTS_DIR / f"{ds}.json")
        if not m:
            continue
        for r in m["rows"]:
            lookup[r["video_id"]] = r
    return lookup


def build_calibration_sample(
    pairs: list[dict[str, Any]],
    lookup: dict[str, dict[str, Any]],
    n_total: int = 60,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample ~60 stratified Tier-1 within-dataset pairs."""
    rng = random.Random(seed)
    tier1_pairs = []
    for p in pairs:
        if p.get("is_cross_dataset"):
            continue
        ds = p.get("dataset_a")
        if ds not in TIER1_DATASETS or p.get("dataset_b") != ds:
            continue
        assert_tier1_visual_allowed(ds)
        tier1_pairs.append(p)

    # Buckets: auto_link (10), high_review (15), gray_zone (20), hard_negative_bg (15)
    quotas = {
        "auto_link": max(1, round(n_total * 10 / 60)),
        "high_review": max(1, round(n_total * 15 / 60)),
        "gray_zone": max(1, round(n_total * 20 / 60)),
        "hard_negative_bg": max(1, round(n_total * 15 / 60)),
    }

    buckets: dict[str, list[dict[str, Any]]] = {k: [] for k in quotas}
    for p in tier1_pairs:
        zone = p.get("zone", "review_candidate")
        score = float(p.get("dup_score", 0.0))
        if zone == "auto_link":
            buckets["auto_link"].append(p)
        elif zone == "review_candidate" and score >= 0.72:
            buckets["high_review"].append(p)
        elif zone == "review_candidate" or (0.50 <= score < 0.72):
            buckets["gray_zone"].append(p)
        else:
            buckets["hard_negative_bg"].append(p)

    def _priority_sort_key(p: dict[str, Any]) -> tuple[int, int, float]:
        # Always include AIRTLab *review* candidates (only ~11 pairs), while keeping
        # background_only/gray_zone balanced across Tier-1 (prioritizing Bus official-split crossings).
        ra, rb = lookup.get(p["a"], {}), lookup.get(p["b"], {})
        is_airt_rev = 0 if (p["dataset_a"] == "airtlab" and p.get("zone") == "review_candidate") else 1
        cross_official = (
            0
            if (
                ra.get("official_split")
                and rb.get("official_split")
                and ra.get("official_split") != rb.get("official_split")
            )
            else 1
        )
        return (is_airt_rev, cross_official, rng.random())

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for bucket_name, quota in quotas.items():
        pool = sorted(buckets[bucket_name], key=_priority_sort_key)
        picked = pool[:quota]
        for p in picked:
            if p["id"] not in seen_ids:
                seen_ids.add(p["id"])
                selected.append(p | {"stratum": bucket_name})

    # If some buckets were smaller than quota, top up from remaining pool (preferring gray_zone).
    if len(selected) < n_total:
        leftover = [
            p | {"stratum": "top_up"}
            for b in ("gray_zone", "high_review", "hard_negative_bg", "auto_link")
            for p in sorted(buckets[b], key=_priority_sort_key)
            if p["id"] not in seen_ids
        ]
        for p in leftover:
            if len(selected) >= n_total:
                break
            seen_ids.add(p["id"])
            selected.append(p)

    # Shuffle display order deterministically to prevent ordering bias during review.
    rng.shuffle(selected)
    return selected


def cmd_sample(n_total: int = 60, seed: int = 42) -> dict[str, Any]:
    cand_data = read_json(CANDIDATES_PATH)
    if not cand_data:
        raise FileNotFoundError(f"Run `python -m src.audit.dedup` first ({CANDIDATES_PATH} missing).")
    lookup = _load_clip_lookup()
    sample = build_calibration_sample(cand_data["pairs"], lookup, n_total=n_total, seed=seed)
    strata_counts = Counter(p["stratum"] for p in sample)
    ds_counts = Counter(p["dataset_a"] for p in sample)
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "seed": seed,
        "requested_n": n_total,
        "actual_n": len(sample),
        "strata_counts": dict(strata_counts),
        "dataset_counts": dict(ds_counts),
        "pairs": sample,
    }
    write_json(SAMPLE_PATH, payload)
    print(
        f"[Calibrate] Sampled {len(sample)} Tier-1 pairs -> {SAMPLE_PATH.as_posix()} | "
        f"strata={dict(strata_counts)} | datasets={dict(ds_counts)}",
        flush=True,
    )
    return payload


def _metrics_at_threshold(scores: np.ndarray, y: np.ndarray, tau: float) -> dict[str, Any]:
    pred = (scores >= tau).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    fnr = fn / max(1, fn + tp)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {
        "threshold": round(float(tau), 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "fpr": round(float(fpr), 4),
        "fnr": round(float(fnr), 4),
        "f1": round(float(f1), 4),
    }


def fit_calibration(
    sample_pairs: list[dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    target_recall: float = 0.98,
) -> dict[str, Any]:
    """Fit leakage-averse dup_score threshold tau* and report exact validation metrics.

    Label mapping:
      - 'duplicate' (or legacy 'same') -> positive (y = 1, link in cluster_id)
      - 'same_scene'                   -> hard negative (y = 0, do NOT link)
      - 'different'                    -> negative (y = 0, do NOT link)
    """
    # Separate un-scored Bus cross-camera spot-checks from within-camera threshold calibration.
    cross_cam_rows: list[tuple[dict[str, Any], int]] = []
    rows: list[tuple[dict[str, Any], int, str]] = []
    for p in sample_pairs:
        lbl = labels.get(p["id"], {}).get("decision")
        if lbl not in ("duplicate", "same", "same_scene", "different"):
            continue
        is_dup = 1 if lbl in ("duplicate", "same") else 0
        if p.get("stratum") == "bus_cross_cam_check":
            cross_cam_rows.append((p, is_dup))
            continue
        raw_lbl = "duplicate" if is_dup else ("same_scene" if lbl == "same_scene" else "different")
        rows.append((p, is_dup, raw_lbl))

    cross_cam_audit = {
        "reviewed": len(cross_cam_rows),
        "synced_events_found": sum(lbl for _, lbl in cross_cam_rows),
    }

    if len(rows) < 10:
        raise ValueError(f"Need at least 10 labeled pairs to fit calibration (got {len(rows)}).")

    scores = np.array([float(p["dup_score"]) for p, _, _ in rows], dtype=np.float64)
    y = np.array([lbl for _, lbl, _ in rows], dtype=int)
    n_pos = int(y.sum())
    n_neg = int((1 - y).sum())
    label_counts = Counter(raw_lbl for _, _, raw_lbl in rows)

    # When zero positive duplicates exist in the Tier-1 review sample (e.g. all
    # 60 stratified pairs confirmed negative), lock an empirical negative-ceiling
    # threshold just above max_negative_score (rounded up to nearest 0.05) and
    # report the exact one-sided 95% Clopper-Pearson upper bound on residual rate.
    max_neg_score = float(scores[y == 0].max()) if n_neg > 0 else None
    clopper_pearson_95_upper = None
    if n_pos == 0:
        assert max_neg_score is not None
        calibration_mode = "empirical_negative_ceiling"
        tau_star = round(min(0.95, math.ceil((max_neg_score + 1e-4) * 20.0) / 20.0), 4)
        chosen = _metrics_at_threshold(scores, y, tau_star)
        best_f1 = chosen
        clopper_pearson_95_upper = round(1.0 - 0.05 ** (1.0 / len(rows)), 4)
    else:
        calibration_mode = "supervised_recall_constrained"
        grid = np.unique(np.concatenate([np.linspace(0.0, 1.0, 101), scores]))
        best: dict[str, Any] | None = None
        best_f1 = None
        for tau in grid:
            m = _metrics_at_threshold(scores, y, float(tau))
            if best_f1 is None or (m["f1"], m["threshold"]) > (best_f1["f1"], best_f1["threshold"]):
                best_f1 = m
            if m["recall"] >= target_recall and (
                best is None
                or (m["precision"], m["threshold"]) > (best["precision"], best["threshold"])
            ):
                best = m
        chosen = best or best_f1
        assert chosen is not None

    # Verify auto_link precision separately
    auto_rows = [(p, lbl) for p, lbl, _ in rows if p.get("zone") == "auto_link"]
    auto_tp = sum(lbl for _, lbl in auto_rows)
    auto_precision = round(auto_tp / len(auto_rows), 4) if auto_rows else None

    # Fixed-CCTV hard-negative rejection rate for 'same_scene' pairs
    ss_rows = [p for p, _, raw_lbl in rows if raw_lbl == "same_scene"]
    ss_rejected = sum(1 for p in ss_rows if float(p["dup_score"]) < chosen["threshold"])
    ss_false_merged = len(ss_rows) - ss_rejected
    ss_audit = {
        "total": len(ss_rows),
        "correctly_rejected": ss_rejected,
        "false_merged": ss_false_merged,
        "rejection_rate": round(ss_rejected / len(ss_rows), 4) if ss_rows else None,
    }

    # AUC metrics when both classes are present
    roc_auc = round(float(roc_auc_score(y, scores)), 4) if (n_pos > 0 and n_neg > 0) else None
    pr_auc = (
        round(float(average_precision_score(y, scores)), 4) if (n_pos > 0 and n_neg > 0) else None
    )

    # Stratified 5-fold CV estimate (when enough examples exist in both classes)
    cv_summary = None
    if min(n_pos, n_neg) >= 5:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        fold_precs, fold_recs = [], []
        for tr, va in skf.split(scores, y):
            s_tr, y_tr = scores[tr], y[tr]
            s_va, y_va = scores[va], y[va]
            fold_best = None
            for tau in np.linspace(0.0, 1.0, 101):
                mt = _metrics_at_threshold(s_tr, y_tr, float(tau))
                if mt["recall"] >= target_recall and (
                    fold_best is None
                    or (mt["precision"], mt["threshold"]) > (fold_best["precision"], fold_best["threshold"])
                ):
                    fold_best = mt
            tau_f = fold_best["threshold"] if fold_best else chosen["threshold"]
            mv = _metrics_at_threshold(s_va, y_va, float(tau_f))
            fold_precs.append(mv["precision"])
            fold_recs.append(mv["recall"])
        cv_summary = {
            "n_splits": 5,
            "mean_precision": round(float(np.mean(fold_precs)), 4),
            "std_precision": round(float(np.std(fold_precs)), 4),
            "mean_recall": round(float(np.mean(fold_recs)), 4),
            "std_recall": round(float(np.std(fold_recs)), 4),
        }

    # Per-stratum 3-way breakdown
    strata_breakdown: dict[str, dict[str, int]] = {}
    for p, _, raw_lbl in rows:
        st = p.get("stratum", "unknown")
        d = strata_breakdown.setdefault(st, {"duplicate": 0, "same_scene": 0, "different": 0})
        d[raw_lbl] += 1

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "calibration_mode": calibration_mode,
        "score_field": "dup_score",
        "target_recall": target_recall,
        "tau_star": chosen["threshold"],
        "max_negative_score": round(max_neg_score, 4) if max_neg_score is not None else None,
        "clopper_pearson_95_upper_residual_rate": clopper_pearson_95_upper,
        "labeled_pairs": len(rows),
        "positive_duplicate": n_pos,
        "negative_same_scene": int(label_counts.get("same_scene", 0)),
        "negative_different": int(label_counts.get("different", 0)),
        "negative_total": n_neg,
        "metrics_at_tau_star": chosen,
        "best_f1_point": best_f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "auto_link_audit": {
            "reviewed_pairs": len(auto_rows),
            "confirmed_duplicate": auto_tp,
            "precision": auto_precision,
        },
        "same_scene_hard_negative_audit": ss_audit,
        "bus_cross_cam_spot_check": cross_cam_audit,
        "cv_5fold": cv_summary,
        "strata_breakdown": strata_breakdown,
    }


def cmd_fit(target_recall: float = 0.98) -> dict[str, Any]:
    sample = read_json(SAMPLE_PATH)
    if not sample:
        raise FileNotFoundError(f"Missing sample queue: {SAMPLE_PATH}")
    labels = read_json(LABELS_PATH, {})
    report = fit_calibration(sample["pairs"], labels, target_recall=target_recall)
    write_json(CALIBRATION_REPORT_PATH, report)
    m = report["metrics_at_tau_star"]
    print(
        f"[Calibrate] tau*={report['tau_star']} | n={report['labeled_pairs']} "
        f"(dup={report['positive_duplicate']}, same_scene={report['negative_same_scene']}, "
        f"diff={report['negative_different']}) | "
        f"P={m['precision']} R={m['recall']} FPR={m['fpr']} ROC-AUC={report['roc_auc']} "
        f"-> {CALIBRATION_REPORT_PATH.as_posix()}",
        flush=True,
    )
    return report


_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>Tier-1 Dedup Calibration</title>
<style>
body { font-family: system-ui, sans-serif; background:#111; color:#eee; margin:16px 20px; }
.bar { display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; }
.meta { background:#1e1e1e; padding:10px 14px; border-radius:8px; margin-bottom:12px; font-size:13px; line-height:1.5; }
.videos { display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-bottom:12px; }
.card { background:#181818; border:1px solid #2c2c2c; border-radius:8px; padding:10px; }
.card video { width:100%; max-height:360px; background:#000; border-radius:6px; display:block; }
.strip { display:grid; grid-template-columns:repeat(5, 1fr); gap:4px; margin-top:8px; }
.strip img { width:100%; border-radius:3px; border:1px solid #333; background:#000; }
.label { font-size:12px; color:#ccc; margin-bottom:6px; word-break:break-all; }
.controls { display:flex; gap:10px; align-items:center; margin-bottom:12px; }
.actions { display:flex; flex-wrap:wrap; gap:10px; margin-top:6px; }
button { font-size:14px; padding:10px 18px; border:none; border-radius:6px; cursor:pointer; font-weight:600; }
.dup { background:#2e7d32; color:#fff; }
.scene { background:#ef6c00; color:#fff; }
.diff { background:#c62828; color:#fff; }
.skip { background:#455a64; color:#fff; }
.sync { background:#37474f; color:#fff; font-size:13px; padding:7px 14px; }
.nav a { color:#90caf9; margin-left:14px; text-decoration:none; }
.tag { display:inline-block; background:#333; padding:2px 8px; border-radius:4px; margin-right:6px; }
.badge-dup { background:#2e7d32; }
.badge-scene { background:#ef6c00; }
.badge-diff { background:#c62828; }
</style></head><body>
<div class="bar">
  <div><strong>Tier-1 Calibration Review</strong> &mdash; {{ done }} / {{ total }} labeled (pair {{ idx + 1 }} / {{ total }})</div>
  <div class="nav">
    {% if idx > 0 %}<a href="/?i={{ idx - 1 }}">&larr; Prev</a>{% endif %}
    {% if idx + 1 < total %}<a href="/?i={{ idx + 1 }}">Next &rarr;</a>{% endif %}
  </div>
</div>
{% if pair %}
<div class="meta">
  <span class="tag">{{ pair.dataset_a }}</span>
  <span class="tag">stratum: {{ pair.stratum }}</span>
  <span class="tag">zone: {{ pair.zone }}</span>
  <span class="tag">dup_score: <b>{{ pair.dup_score }}</b></span>
  {% if decision %}<span class="tag {{ 'badge-dup' if decision in ('duplicate','same') else ('badge-scene' if decision == 'same_scene' else 'badge-diff') }}">current: <b>{{ decision }}</b></span>{% endif %}<br>
  DINO aligned cos: <b>{{ pair.dino_aligned_cos }}</b> (min {{ pair.dino_aligned_min_cos }}) |
  DINO delta cos: <b>{{ pair.dino_delta_cos }}</b> |
  pHash: {{ pair.phash }} | dHash: {{ pair.dhash }} | motion: {{ pair.motion }} | shift: {{ pair.offset }}
</div>
<div class="controls">
  <button type="button" class="sync" onclick="toggleBoth()">Play / Pause Both [Space]</button>
  <button type="button" class="sync" onclick="restartBoth()">Restart Both [R]</button>
</div>
<div class="videos">
  <div class="card">
    <div class="label"><b>Clip A:</b> {{ clip_a.rel_path }} ({{ clip_a.width }}&times;{{ clip_a.height }}, {{ clip_a.num_frames }}f, split={{ clip_a.official_split or 'none' }})</div>
    <video id="vidA" src="/video/{{ pair.a }}" controls loop muted playsinline preload="metadata"></video>
    <div class="strip">{% for k in range(5) %}<img src="/frame/{{ pair.a }}/{{ k }}" alt="A{{ k }}">{% endfor %}</div>
  </div>
  <div class="card">
    <div class="label"><b>Clip B:</b> {{ clip_b.rel_path }} ({{ clip_b.width }}&times;{{ clip_b.height }}, {{ clip_b.num_frames }}f, split={{ clip_b.official_split or 'none' }})</div>
    <video id="vidB" src="/video/{{ pair.b }}" controls loop muted playsinline preload="metadata"></video>
    <div class="strip">{% for k in range(5) %}<img src="/frame/{{ pair.b }}/{{ k }}" alt="B{{ k }}">{% endfor %}</div>
  </div>
</div>
<form method="post" action="/label/{{ pair.id }}?i={{ idx }}" class="actions">
  <input type="hidden" name="token" value="{{ token }}">
  <button class="dup" name="decision" value="duplicate">[1] Duplicate (Link)</button>
  <button class="scene" name="decision" value="same_scene">[2] Same Scene (Different Event)</button>
  <button class="diff" name="decision" value="different">[3] Different</button>
  <button class="skip" name="decision" value="skip">[4] Skip</button>
</form>
<script>
const vA = document.getElementById('vidA');
const vB = document.getElementById('vidB');
function toggleBoth() {
  if (!vA || !vB) return;
  if (vA.paused || vB.paused) { vA.play(); vB.play(); } else { vA.pause(); vB.pause(); }
}
function restartBoth() {
  if (!vA || !vB) return;
  vA.currentTime = 0; vB.currentTime = 0; vA.play(); vB.play();
}
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
  if (e.key === '1') document.querySelector('.dup').click();
  if (e.key === '2') document.querySelector('.scene').click();
  if (e.key === '3') document.querySelector('.diff').click();
  if (e.key === '4') document.querySelector('.skip').click();
  if (e.code === 'Space') { e.preventDefault(); toggleBoth(); }
  if (e.key === 'r' || e.key === 'R') { e.preventDefault(); restartBoth(); }
  if (e.key === 'ArrowRight' && {{ idx + 1 }} < {{ total }}) location.href='/?i={{ idx + 1 }}';
  if (e.key === 'ArrowLeft' && {{ idx }} > 0) location.href='/?i={{ idx - 1 }}';
});
</script>
{% else %}
<div class="meta">No calibration sample loaded. Run <code>python -m src.audit.calibrate sample</code> first.</div>
{% endif %}
</body></html>"""


def create_review_app() -> Flask:
    app = Flask(__name__)
    app.config["TRUSTED_HOSTS"] = ["127.0.0.1", "localhost"]
    token = secrets.token_hex(24)
    lock = Lock()
    sample = read_json(SAMPLE_PATH, {"pairs": []})
    pairs = sample.get("pairs", [])
    lookup = _load_clip_lookup()
    allowed_ids = set()
    for p in pairs:
        assert_tier1_visual_allowed(p["dataset_a"])
        assert_tier1_visual_allowed(p["dataset_b"])
        allowed_ids.add(p["a"])
        allowed_ids.add(p["b"])

    @app.after_request
    def _headers(resp: Response) -> Response:
        resp.headers["Cache-Control"] = "no-store"
        resp.headers["X-Content-Type-Options"] = "nosniff"
        return resp

    @app.get("/")
    def home() -> str:
        labels = read_json(LABELS_PATH, {})
        idx = max(0, min(len(pairs) - 1, request.args.get("i", 0, type=int))) if pairs else 0
        pair = pairs[idx] if pairs else None
        done = sum(
            1
            for p in pairs
            if labels.get(p["id"], {}).get("decision")
            in ("duplicate", "same_scene", "different", "same")
        )
        return render_template_string(
            _HTML,
            pair=pair,
            clip_a=lookup[pair["a"]] if pair else None,
            clip_b=lookup[pair["b"]] if pair else None,
            idx=idx,
            total=len(pairs),
            done=done,
            decision=labels.get(pair["id"], {}).get("decision") if pair else None,
            token=token,
        )

    @app.post("/label/<pid>")
    def label(pid: str) -> Any:
        if request.form.get("token") != token:
            abort(403)
        decision = request.form.get("decision")
        if decision not in ("duplicate", "same_scene", "different", "skip"):
            abort(400)
        with lock:
            labels = read_json(LABELS_PATH, {})
            if decision == "skip":
                labels.pop(pid, None)
            else:
                labels[pid] = {"decision": decision, "time": datetime.now(UTC).isoformat()}
            write_json(LABELS_PATH, labels)
        nxt = min(len(pairs) - 1, request.args.get("i", 0, type=int) + 1)
        return redirect(url_for("home", i=nxt), code=303)

    @app.get("/video/<video_id>")
    def video(video_id: str) -> Response:
        if video_id not in allowed_ids:
            abort(404)
        row = lookup[video_id]
        # Hard ethical guard on every served video stream.
        assert_tier1_visual_allowed(row["dataset"])
        path = resolve_preferred_video(row)
        return send_file(path, mimetype="video/mp4", conditional=True)

    @app.get("/frame/<video_id>/<int:k>")
    def frame(video_id: str, k: int) -> Response:
        if video_id not in allowed_ids or not (0 <= k < 5):
            abort(404)
        row = lookup[video_id]
        # Hard ethical guard on every served pixel.
        assert_tier1_visual_allowed(row["dataset"])
        path = resolve_preferred_video(row)
        keyframes, _ = decode_5_keyframes(path)
        rgb = keyframes[k]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        tw = 320
        th = max(1, round(tw * h / max(1, w)))
        small = cv2.resize(bgr, (tw, th), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            abort(500)
        return Response(buf.tobytes(), mimetype="image/jpeg")

    return app


def cmd_extend(top_bus: int = 90, cross_res_bus: int = 20, seed: int = 42) -> dict[str, Any]:
    """Append Round-2 Tier-1 Bus pairs while preserving existing Round-1 pairs & labels."""
    assert_tier1_visual_allowed("bus")
    sample = read_json(SAMPLE_PATH)
    if not sample or "pairs" not in sample:
        raise FileNotFoundError(f"Missing Round-1 sample queue: {SAMPLE_PATH}")
    cand_data = read_json(CANDIDATES_PATH)
    if not cand_data:
        raise FileNotFoundError(f"Missing candidates: {CANDIDATES_PATH}")
    lookup = _load_clip_lookup()

    existing_pairs: list[dict[str, Any]] = list(sample["pairs"])
    seen_ids: set[str] = {p["id"] for p in existing_pairs}
    rng = random.Random(seed)

    # 1) Next top-scoring unreviewed Bus Violence pairs (prioritizing official-split boundary crossings).
    bus_cands = [
        p
        for p in cand_data["pairs"]
        if not p.get("is_cross_dataset")
        and p.get("dataset_a") == "bus"
        and p.get("dataset_b") == "bus"
        and p["id"] not in seen_ids
    ]

    def _round2_key(p: dict[str, Any]) -> tuple[int, float, str]:
        ra, rb = lookup.get(p["a"], {}), lookup.get(p["b"], {})
        cross_official = (
            0
            if (
                ra.get("official_split")
                and rb.get("official_split")
                and ra.get("official_split") != rb.get("official_split")
            )
            else 1
        )
        return (cross_official, -float(p.get("dup_score", 0.0)), p["id"])

    bus_cands.sort(key=_round2_key)
    added_top: list[dict[str, Any]] = []
    for p in bus_cands[:top_bus]:
        seen_ids.add(p["id"])
        added_top.append(p | {"stratum": "round2_top_bus"})

    # 2) Same-class, equal-duration (48f) cross-resolution Bus pairs (960x540 vs 1280x960)
    # to empirically check whether Bus camera indices correspond to synced events.
    bus_960 = [
        r
        for r in lookup.values()
        if r["dataset"] == "bus" and (r.get("width"), r.get("height")) == (960, 540) and r.get("num_frames") == 48
    ]
    bus_1280 = [
        r
        for r in lookup.values()
        if r["dataset"] == "bus" and (r.get("width"), r.get("height")) == (1280, 960) and r.get("num_frames") == 48
    ]
    rng.shuffle(bus_960)
    rng.shuffle(bus_1280)
    added_cross: list[dict[str, Any]] = []
    for label_val in (1, 0):
        c960 = [r for r in bus_960 if r["label"] == label_val]
        c1280 = [r for r in bus_1280 if r["label"] == label_val]
        target_k = cross_res_bus // 2
        for ra, rb in zip(c960, c1280):
            if len([x for x in added_cross if lookup[x["a"]]["label"] == label_val]) >= target_k:
                break
            pid = "-".join(sorted((ra["video_id"], rb["video_id"])))
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            added_cross.append(
                {
                    "id": pid,
                    "a": ra["video_id"],
                    "b": rb["video_id"],
                    "dataset_a": "bus",
                    "dataset_b": "bus",
                    "is_cross_dataset": False,
                    "source": "cross_res_check",
                    "phash": 0.0,
                    "dhash": 0.0,
                    "hits": 0,
                    "offset": 0,
                    "motion": 0.0,
                    "dino_mean_cos": None,
                    "dino_max_cos": None,
                    "dino_aligned_cos": None,
                    "dino_aligned_min_cos": None,
                    "dino_delta_cos": None,
                    "dup_score": 0.0,
                    "zone": "cross_cam_check",
                    "priority": False,
                    "stratum": "bus_cross_cam_check",
                }
            )

    combined = existing_pairs + added_top + added_cross
    strata_counts = Counter(p["stratum"] for p in combined)
    ds_counts = Counter(p["dataset_a"] for p in combined)
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "seed": seed,
        "round1_n": len(existing_pairs),
        "round2_top_bus_n": len(added_top),
        "round2_cross_cam_bus_n": len(added_cross),
        "actual_n": len(combined),
        "strata_counts": dict(strata_counts),
        "dataset_counts": dict(ds_counts),
        "pairs": combined,
    }
    write_json(SAMPLE_PATH, payload)
    print(
        f"[Calibrate] Extended sample: {len(existing_pairs)} + {len(added_top)} top_bus + "
        f"{len(added_cross)} cross_cam_bus = {len(combined)} total pairs -> {SAMPLE_PATH.as_posix()}",
        flush=True,
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Stratified Tier-1 dedup calibration")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_s = sub.add_parser("sample", help="Build ~60-pair stratified Tier-1 sample")
    p_s.add_argument("--n", type=int, default=60)
    p_s.add_argument("--seed", type=int, default=42)
    p_e = sub.add_parser("extend", help="Append Round-2 Tier-1 Bus pairs (keeps Round-1 labels)")
    p_e.add_argument("--top-bus", type=int, default=90)
    p_e.add_argument("--cross-res-bus", type=int, default=20)
    p_e.add_argument("--seed", type=int, default=42)
    p_r = sub.add_parser("review", help="Launch loopback-only Tier-1 review UI")
    p_r.add_argument("--port", type=int, default=8878)
    p_f = sub.add_parser("fit", help="Fit leakage-averse threshold tau* from labels")
    p_f.add_argument("--target-recall", type=float, default=0.98)
    args = parser.parse_args()

    if args.cmd == "sample":
        cmd_sample(n_total=args.n, seed=args.seed)
    elif args.cmd == "extend":
        cmd_extend(top_bus=args.top_bus, cross_res_bus=args.cross_res_bus, seed=args.seed)
    elif args.cmd == "review":
        app = create_review_app()
        print(f"[Calibrate] Open http://127.0.0.1:{args.port}/ (loopback only, Tier-1 only)", flush=True)
        app.run(host="127.0.0.1", port=args.port, debug=False, use_reloader=False)
    elif args.cmd == "fit":
        cmd_fit(target_recall=args.target_recall)


if __name__ == "__main__":
    main()
