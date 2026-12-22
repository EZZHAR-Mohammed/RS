"""Integration suite using an isolated local fixture database with Alembic head."""

from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from backend.app.artifacts import manifest
from backend.app.config import ART, MEDIA, MODE, engine, safe_file
from backend.app.main import app
from backend.app.schema_v1 import events, live, recs, sims

API = "/api/v1"
pytestmark = pytest.mark.skipif(MODE != "fixture", reason="Base dédiée de démonstration requise")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_input(client):
    assert client.get("/health").json()["database"] == "postgresql"
    assert "/api/v1/models" in client.get("/openapi.json").json()["paths"]
    result = client.post(API + "/feed/session", json={"consent": False})
    assert result.status_code == 403 and result.json()["request_id"]
    assert (
        client.post(
            API + "/feed/session", json={"consent": True}, headers={"Origin": "https://example.invalid"}
        ).status_code
        == 403
    )
    assert client.post(API + "/training/start", json={"model": "bad"}).status_code == 422
    assert client.get(API + "/models/missing/architecture").status_code == 503
    assert (
        client.post(API + "/feed/session", json={"consent": True, "model_version": "E7"}).status_code
        == 503
    )
    with pytest.raises(ValueError):
        safe_file(MEDIA, "../.env")
    with pytest.raises(ValueError):
        manifest("../demo-ahsa")


def test_dataset(client):
    data = client.get(API + "/dataset/stats").json()
    assert data["n"] == sum(v for _, v in data["ratio_hist"]) > 0
    assert data["n"] == sum(v for _, v in data["normalized_hist"])
    assert len(data["categories"]) > 1
    assert client.get(API + "/dataset/stats?split=test").status_code == 422
    page = client.get(API + "/dataset/items?limit=1").json()
    assert page["next_cursor"] == 1
    assert client.get(API + "/dataset/items?cursor=1&limit=1").json()["items"] != page["items"]
    assert not client.get(API + "/dataset/items", params={"search": "' OR true --"}).json()["items"]
    assert client.get(API + "/dataset/users?supported=true").json()["items"]
    assert client.get(API + "/dataset/users/0/history").json()["items"]
    assert client.get(API + "/dataset/users/0/history?limit=-1").status_code == 422


def test_media(client):
    assert client.get(API + "/feed/options").json()["experimental"] is None
    clips = client.get(API + "/videos").json()
    assert all(c["source_url"].startswith("local:") for c in clips)
    assert len(clips) >= 12
    partial = client.get(clips[0]["media_url"], headers={"Range": "bytes=0-31"})
    assert partial.status_code == 206 and len(partial.content) == 32
    assert partial.headers["content-type"].startswith("video/")
    assert client.get(clips[0]["thumbnail_url"]).headers["content-type"].startswith("image/")
    assert client.get("/media/absent/video").status_code == 404
    assert client.get("/media/..%2F.env/video").status_code == 404


def test_live_atomic_idempotent_and_deletion(client):
    state = client.post(API + "/feed/session", json={"consent": True, "preferences": ["Relief"]}).json()
    rid = state["recommendation"]["id"]
    sid = state["id"]
    root = API + "/feed/" + sid
    headers = {"X-Session-Key": state["key"]}
    try:
        assert client.get(root + "/state").status_code == 404
        assert client.get(API + "/recommendations/" + rid + "/explanation").status_code == 404
        assert state["recommendation"]["scores"]["q_value"] is None
        item = state["recommendation"]["item"]
        assert item["category_paths"][0][0] == "Relief"
        payload = {
            "event_id": str(uuid4()),
            "recommendation_id": rid,
            "state_version": state["state_version"],
            "duration_ms": item["duration_ms"],
            "watch_ms": 30,
            "feedback": {"dislike": True, "hide_topic": True},
        }
        assert (
            client.post(
                root + "/feedback", json={**payload, "duration_ms": 100}, headers=headers
            ).status_code
            == 422
        )
        with ThreadPoolExecutor(2) as pool:
            replies = list(
                pool.map(lambda _: client.post(root + "/feedback", json=payload, headers=headers), [1, 2])
            )
        assert all(r.status_code == 200 for r in replies)
        current = replies[0].json()
        assert current == replies[1].json()
        assert current["recommendation"]["item"]["category_paths"][0][0] != "Relief"
        assert len(current["history"]) == 1
        assert current["history"][0]["watch_ratio"] == pytest.approx(30 / item["duration_ms"])
        assert (
            client.post(
                root + "/feedback", json={**payload, "event_id": str(uuid4())}, headers=headers
            ).status_code
            == 409
        )
        engine.dispose()
        assert client.get(root + "/state", headers=headers).json() == current
        n = client.post(
            root + "/next",
            json={"client_request_id": str(uuid4()), "state_version": current["state_version"]},
            headers=headers,
        )
        assert len(n.json()["history"]) == 2
        ended = client.post(
            root + "/end", json={"state_version": n.json()["state_version"]}, headers=headers
        )
        assert ended.json()["status"] == "ended"
    finally:
        assert client.delete(root, headers=headers).status_code == 200
    assert client.get(root + "/state", headers=headers).status_code == 404
    with engine.connect() as db:
        for table, key in (
            (live, live.c.id),
            (events, events.c.live_session_id),
            (recs, recs.c.live_session_id),
        ):
            assert db.scalar(select(func.count()).select_from(table).where(key == sid)) == 0


def test_expiry_and_horizon(client, monkeypatch):
    from datetime import timedelta

    from backend.app import live as feed

    # Use a larger pool of existing database clips by cycling IDs between decisions.
    original = feed.rank
    monkeypatch.setattr(feed, "rank", lambda clips, prefs, past: original(clips, prefs, []))
    s = client.post(API + "/feed/session", json={"consent": True}).json()
    headers = {"X-Session-Key": s["key"]}
    root = API + "/feed/" + s["id"]
    try:
        for step in range(1, 21):
            assert s["recommendation"]["step"] == step
            s = client.post(
                root + "/next",
                json={"client_request_id": str(uuid4()), "state_version": s["state_version"]},
                headers=headers,
            ).json()
        assert s["status"] == "ended" and len(s["history"]) == 20
        with monkeypatch.context() as clock:
            later = feed.now() + timedelta(days=2)
            clock.setattr(feed, "now", lambda: later)
            assert client.get(root + "/state", headers=headers).status_code == 410
    finally:
        client.delete(root, headers=headers)


@pytest.mark.parametrize("mode", ["replay", "contextual"])
def test_simulation_and_explanation(client, mode):
    keys = ["demo-cql", "demo-ahsa", "popularity"]
    if not (ART / "runs" / keys[0] / "manifest.json").exists():
        pytest.skip("Préparer les deux checkpoints de démonstration")
    assert set(keys) <= {m["id"] for m in client.get(API + "/models").json() if m["ready"]}
    assert client.get(API + "/models/demo-ahsa/architecture").json()["parameters"] > 0
    request = {"models": keys, "user_id": 0, "mode": mode, "seed": 42, "horizon": 2}
    state = client.post(API + "/simulations", json=request).json()
    sid = state["id"]
    root = API + "/simulations/" + sid
    try:
        for n in (1, 2):
            body = {"state_version": state["state_version"]}
            reply = client.post(root + "/step", json=body)
            assert reply.status_code == 200, reply.text
            state = reply.json()
            assert state["current_step"] == n
            assert client.post(root + "/step", json=body).status_code == 409
            for key in keys:
                history = state["policies"][key]
                assert len({d["video_id"] for d in history}) == n
                assert history[-1]["source"] == ("observed" if mode == "replay" else "predicted")
                assert (history[-1]["watch_ratio"] is None) == (mode == "contextual")
            decision = state["policies"]["demo-ahsa"][-1]
            trace = client.get(
                API + "/recommendations/" + decision["recommendation_id"] + "/explanation"
            ).json()
            assert trace["q"] == decision["q"] and trace["q"] is not None
        assert client.get(root).json()["status"] == "ended"
    finally:
        with engine.begin() as db:
            db.execute(sims.delete().where(sims.c.id == sid))


def test_export(client):
    rows = client.get(API + "/evaluation/compare").json()
    result = client.get(API + "/evaluation/export")
    if not rows:
        assert result.status_code == 404
    else:
        assert result.status_code == 200 and "metric" in result.text
        assert client.get(API + "/evaluation/export?format=json").json() == rows
        assert all(r["mode"] == "fixture" and r["split"] in ("small_eval", "val") for r in rows)
    assert all(
        report["mode"] == "fixture" for report in client.get(API + "/evaluation/aggregates").json()
    )
