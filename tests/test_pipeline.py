import re

import numpy as np
import pytest

from q1.audit import AUDIT, REVIEWS, Components, hashes, match
from q1.common import DATA, read, save
from q1.dashboard import create_app
from q1.fetch import describe, fetch, scfd_sources
from q1.plan import grid, load_rows, partitions
from q1.splits import REPORT, layout, split
from q1.streaming import StreamingHysteresis


def clip(key, ds="airtlab", groups=None):
    return {
        "dataset": ds,
        "video_id": key,
        "rel_path": f"{ds}/{key}.mp4",
        "sha256": key,
        "groups": groups or [],
        "hashes": [[5, 6]] * 5,
        "motion": [2, 3, 4, 5],
        "label": 1,
        "frames": 30,
        "fps": 30,
        "width": 1920,
        "height": 1080,
        "official_split": "",
    }


def test_sources():
    with pytest.raises(ValueError):
        fetch("rwf2000")

    def pair(label, cam):
        return describe("airtlab", f"root/{label}/{cam}/1.mp4", {})["groups"]

    assert (
        pair("violent", "cam1")
        == pair("violent", "cam2")
        != pair("non-violent", "cam2")
    )
    assert describe("vioperu", "false_positives_validation/foo.avi", {}) is None
    s = scfd_sources(
        "https://www.youtube.com/watch?v=A\nfi001: start\nhttps://www.youtube.com/watch?v=B\nfi001: start\nnofi062 - nofi076 : CamNet Dataset\nnofi076 - nofi091 : Synopsis dataset"
    )
    assert s["fi001"] == ["A", "B"] and s["nofi076"] == ["CamNet", "Synopsis"]


def test_components_and_near_match():
    a, b, c, d = [clip(x) for x in "abcd"]
    a["groups"] = b["groups"] = ["1"]
    c["sha256"] = b["sha256"]
    d["dataset"] = "scfd"
    base = Components([a, b, c, d])
    assert base.root("c") == base.root("a") != base.root("d")
    assert match([a, b, c]) == []
    d["hashes"][:2] = [[2**64 - 1] * 2] * 2
    assert match([c, d])[0]["hits"] == 3
    d["hashes"][2] = [2**64 - 1] * 2
    assert match([c, d]) == []
    assert (
        len(hashes(np.zeros((10, 10), np.uint8), np.zeros((32, 32), np.float32))) == 2
    )


def test_rotations_and_official_leak():
    rows = [
        {
            "video_id": str(i),
            "cluster_id": str(i // 2),
            "official_split": "test" if i < 8 else "train",
            "label": (i // 2) % 2,
        }
        for i in range(40)
    ]
    clean, stats, extra = layout(rows, True)
    assert not extra and stats["fraction"] == 0
    assert {v for v, k in clean.items() if k == 0} == {str(i) for i in range(8)}
    rows[0]["cluster_id"] = rows[10]["cluster_id"]
    grouped, stats, comparison = layout(rows, True)
    assert stats["fraction"] == 1 / 8 and comparison["0"] == 0 and comparison["10"] != 0
    assert grouped["0"] == grouped["10"]
    for k in range(5):
        parts = partitions([r | {"fold": grouped[r["video_id"]]} for r in rows], k)
        assert {r["fold"] for r in parts["val"]} == {(k + 1) % 5}
        assert len({r["fold"] for r in parts["train"]}) == 3


def test_grid_and_hysteresis():
    rows = [clip(str(k)) | {"fold": k} for k in range(5)]
    rows[0]["width"] = rows[1]["width"] = 100
    assert grid(partitions(rows, 0)["train"], "ap_sar", 384**2) == [512, 288]
    gate = StreamingHysteresis(1, 0.8, 0.3, 2)
    assert [gate.step(p) for p in [0.9, 0.7, 0.9, 0.9, 0.4, 0.2]] == [
        False,
        False,
        False,
        True,
        True,
        False,
    ]


@pytest.mark.parametrize("ds", ["airtlab", "scfd", "hockey", "ubi"])
def test_dashboard(tmp_path, monkeypatch, ds):
    monkeypatch.chdir(tmp_path)
    rows = [clip("a"), clip("b", ds)]
    save(AUDIT, {"rows": rows, "sources": {ds: "hash"}, "pairs": match(rows)})
    app = create_app()
    app.testing = True
    client = app.test_client()
    html = client.get("/").get_data(as_text=True)
    assert ("<img" in html) == (ds == "airtlab")
    if ds != "airtlab":
        assert client.get("/sample/b/0").status_code == 404
    assert client.post("/review/a-b").status_code == 403
    token = re.search('name="token" value="([^"]+)"', html)[1]
    for value in ("same", "different", "pending"):
        assert (
            client.post(
                "/review/a-b", data={"token": token, "decision": value}
            ).status_code
            == 303
        )
        assert ("a-b" in read(REVIEWS)) == (value != "pending")
    assert client.get("/", headers={"Host": "example.org"}).status_code == 400


def test_review_gate_and_staleness(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = [clip(str(i)) | {"label": i % 2} for i in range(30)]
    save(DATA / "manifests/airtlab.json", {"sha256": "source", "rows": rows})
    save(
        AUDIT,
        {"rows": rows, "sources": {"airtlab": "source"}, "pairs": match(rows[:2])},
    )
    split()
    assert read(REPORT)["datasets"]["airtlab"]["blockers"]
    with pytest.raises(ValueError):
        load_rows("airtlab")
    save(REVIEWS, {"0-1": {"decision": "different"}})
    with pytest.raises(ValueError, match="Stale"):
        load_rows("airtlab")
    split()
    assert len(load_rows("airtlab")) == len(rows)
    (DATA / "splits/airtlab.csv").write_text("changed")
    with pytest.raises(ValueError, match="Edited"):
        load_rows("airtlab")


def test_motion_priority_and_cross_dataset_exclusion(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a, b = clip("a"), clip("b")
    b["motion"] = [(2**64 - 1) ^ x for x in a["motion"]]
    b["hashes"] = [[5 ^ 31, 6 ^ 31]] * 5
    assert not match([a, b])[0]["priority"]
    b["dataset"] = "scfd"
    pair = match([a, b])[0]
    assert pair["priority"]
    rows = []
    sources = {}
    for first in [a, b]:
        ds = first["dataset"]
        subset = [first] + [clip(ds + str(i), ds) | {"label": i % 2} for i in range(29)]
        rows.extend(subset)
        sources[ds] = ds
        save(DATA / "manifests" / (ds + ".json"), {"sha256": ds, "rows": subset})
    save(AUDIT, {"rows": rows, "sources": sources, "pairs": [pair]})
    save(REVIEWS, {"a-b": {"decision": "same"}})
    split()
    assert read(REPORT)["excluded"] == 2
    assert len((DATA / "splits/exclude.csv").read_text().splitlines()) == 3


def test_inventory_rejects_changed_inputs():
    from q1.common import verify_inventory

    with pytest.raises(ValueError, match="Unexpected"):
        verify_inventory("airtlab", [clip("a")])


def test_model_matrix():
    from pathlib import Path

    from q1.plan import designs

    cfg = read(Path("configs/l4.json"))
    primary = list(designs(cfg, "airtlab", "grouped", cfg["seed"]))
    assert [name for name, _, _ in primary] == [
        "x3d_s",
        "x3d_s_mg",
        "swin3d_t",
        "vjepa21_b_probe",
    ]
    extra = list(designs(cfg, "scfd", "grouped", cfg["seed"]))
    assert len(set(extra)) == len(extra) == 13
    assert {geom for name, geom, b in extra if name == "swin3d_t"} == set(
        cfg["geometries"]
    )
    assert ("x3d_s_pool", "ap_sar", 147456) in extra


def test_staging_refuses_html_and_restricted_sources(tmp_path, monkeypatch):
    import requests

    from q1 import stage

    monkeypatch.chdir(tmp_path)
    resp = requests.Response()
    resp.status_code = 200
    resp.headers["Content-Type"] = "text/html"
    resp._content_consumed = True
    monkeypatch.setattr(stage.requests, "get", lambda *a, **kw: resp)
    assert "error" in stage.stage("hockey")
    assert not (DATA / "manifests/hockey.json").exists()
    with pytest.raises(ValueError):
        stage.stage("rwf2000")
    monkeypatch.setattr(
        stage,
        "vid_inventory",
        lambda: [{"restricted": True, "dataFile": {"filename": "restricted.zip"}}],
    )
    assert stage.stage("vid")["files"] == []
