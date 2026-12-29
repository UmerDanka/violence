"""Loopback-only review console. No general media route or static data directory."""

import secrets
from collections import defaultdict
from datetime import UTC, datetime
from threading import Lock

import cv2
from flask import Flask, Response, abort, redirect, render_template, request, url_for

from .audit import AUDIT, REVIEWS
from .common import SOURCES, digest, media, read, save


def create_app():
    app = Flask(__name__)
    app.config["TRUSTED_HOSTS"] = ["127.0.0.1", "localhost"]
    token = secrets.token_hex(24)
    lock = Lock()
    data = read(AUDIT, {"rows": [], "pairs": [], "counts": {}, "sources": {}})
    clips = {r["video_id"]: r for r in data["rows"]}
    pairs = {p["id"]: p for p in data["pairs"]}
    by_digest = defaultdict(list)
    for row in clips.values():
        by_digest[row["sha256"]].append(row["rel_path"])
    exact = [group for group in by_digest.values() if len(group) > 1]
    permitted = {
        p[k]
        for p in pairs.values()
        for k in ("a", "b")
        if all(SOURCES[clips[p[j]]["dataset"]]["tier"] == 1 for j in ("a", "b"))
    }

    @app.after_request
    def local(response):
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; frame-ancestors 'none'; form-action 'self'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.get("/health")
    def health():
        return "q1-review"

    @app.get("/")
    def home():
        reviews = read(REVIEWS, {})
        status = request.args.get("status", "pending")
        ds = request.args.get("dataset", "all")
        scope = request.args.get("scope", "all")
        level = request.args.get("level", "priority")

        def include(p):
            names = {clips[p[k]]["dataset"] for k in ("a", "b")}
            return (
                (ds == "all" or ds in names)
                and (level == "all" or (level == "priority") == p["priority"])
                and (
                    scope == "all"
                    or (scope == "cross" and len(names) > 1)
                    or (scope == "within" and len(names) == 1)
                    or (
                        scope == "boundary"
                        and len(names) == 1
                        and clips[p["a"]]["official_split"]
                        != clips[p["b"]]["official_split"]
                    )
                )
                and (
                    status == "all"
                    or reviews.get(p["id"], {}).get("decision", "pending") == status
                )
            )

        queue = [p for p in pairs.values() if include(p)]
        pos = max(0, min(len(queue) - 1, request.args.get("i", 0, type=int)))
        current = queue[pos] if queue else None
        required = {k for k, p in pairs.items() if p["priority"]}
        done = len(required & reviews.keys())
        return render_template(
            "review.html",
            sources=SOURCES,
            data=data,
            clips=clips,
            total=len(required),
            exact=exact,
            done=done,
            queue=queue,
            pos=pos,
            pair=current,
            reviews=reviews,
            token=token,
            permitted=permitted,
            filters={"status": status, "dataset": ds, "scope": scope, "level": level},
        )

    @app.post("/review/<key>")
    def review(key):
        if key not in pairs:
            abort(404)
        if request.form.get("token") != token:
            abort(403)
        decision = request.form.get("decision")
        if decision not in ("same", "different", "pending"):
            abort(400)
        with lock:
            reviews = read(REVIEWS, {})
            if decision == "pending":
                reviews.pop(key, None)
            else:
                reviews[key] = {
                    "decision": decision,
                    "note": request.form.get("note", "").strip()[:500],
                    "time": datetime.now(UTC).isoformat(),
                }
            save(REVIEWS, reviews)
        return redirect(url_for("home", **request.args.to_dict()), code=303)

    @app.get("/sample/<video_id>/<int:index>")
    def sample(video_id, index):
        if video_id not in permitted or index >= 5:
            abort(404)
        row = clips[video_id]
        if SOURCES[row["dataset"]]["tier"] != 1:
            abort(403)
        path = media(row)
        if digest(path) != row["sha256"]:
            abort(409)
        cap = cv2.VideoCapture(str(path))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, row["indices"][index])
            ok, frame = cap.read()
            if not ok:
                abort(422)
            h, w = frame.shape[:2]
            preview = cv2.resize(
                frame, (640, round(640 * h / w)), interpolation=cv2.INTER_AREA
            )
            return Response(
                cv2.imencode(".jpg", preview)[1].tobytes(), mimetype="image/jpeg"
            )
        finally:
            cap.release()

    return app
