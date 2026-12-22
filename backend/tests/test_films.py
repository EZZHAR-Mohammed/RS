"""Opt-in PostgreSQL integration for the reviewed Commons catalogue and local pilot."""

from math import tanh
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from backend.app import live as feed
from backend.app.config import REAL, engine
from backend.app.main import app
from backend.app.schema_v1 import embeddings, events, live, recs, saturation

pytestmark = pytest.mark.skipif(not REAL, reason="Démarrer en mode réel après import des films")
API = "/api/v1"
BASE = API + "/feed"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_real_replay_closed_before_freeze(client):
    health = client.get("/health").json()
    assert health["replay"] is False and health["replay_contract"] is None
    assert client.get(API + "/dataset/users?frozen=true").status_code == 403
    payload = dict(mode="replay", user_id=1, models=["popularity"], seed=42, horizon=20)
    assert client.post(API + "/simulations", json=payload).status_code == 403


def test_licensed_videos_and_index(client):
    opts = client.get(BASE + "/options").json()
    assert opts["mode"] == "licensed" and opts["experimental"] == feed.live_model.RUN
    assert opts["cold_support"] > 0
    assert client.get(API + "/campaign").status_code == 200
    assert client.get(API + "/evaluation/readiness").status_code == 200
    reports = client.get(API + "/evaluation/aggregates").json()
    controls = next(r for r in reports if r["export_id"] == "pilot-e0")
    assert controls["users"] == 53 and controls["seeds"] == [42, 73, 101]
    assert {r["model"] for r in controls["metrics"]} == {"GRU4Rec", "SASRec"}
    model = feed.live_model.ready()
    assert model and not model.net.encoder.training
    clips = client.get(API + "/videos").json()
    assert len(clips) == len(model.index) == 14
    with engine.connect() as db:
        refs = dict(
            db.execute(
                select(embeddings.c.demo_video_id, embeddings.c.artifact_key).where(
                    embeddings.c.taxonomy_version == "live-v1"
                )
            ).all()
        )
    for c in clips:
        assert model.matches(c) and c["id"].startswith("film-")
        assert refs[c["id"]] == "live/titles.npy#" + str(model.index[c["id"]] - 1)
        assert c["author"] in c["attribution"] and c["license_name"] in c["attribution"]
        assert c["source_url"].startswith("https://commons.wikimedia.org/")
        assert c["license_url"].startswith("https://creativecommons.org/licenses/")
        chunk = client.get(c["media_url"], headers={"Range": "bytes=16-47"})
        assert chunk.status_code == 206 and len(chunk.content) == 32
        assert chunk.headers["content-range"].startswith("bytes 16-47/")
        assert client.get(c["thumbnail_url"]).headers["content-type"] == "image/jpeg"
    assert client.get("/media/clip-01/video").status_code == 404


def test_causal_recommendation_restart_end_and_delete(client):
    data = {"model_version": feed.live_model.RUN, "consent": True, "preferences": ["Animaux"]}
    state = client.post(BASE + "/session", json=data).json()
    sid = state["id"]
    path = BASE + "/" + sid
    headers = {"X-Session-Key": state["key"]}
    ids = []
    try:
        for step in (1, 2):
            d = state["recommendation"]
            ids.append(d["id"])
            s = d["scores"]
            assert d["step"] == step and d["provenance"] == data["model_version"] and d["ood"]
            assert d["item"]["category_paths"][0][0] == "Animaux"
            assert d["windows"] == {"short": 20, "long": 100}
            assert 0 <= s["predicted_watch_ratio"] <= 1 and d["exposure"]
            assert d["score"] == pytest.approx(1 / step + 1.5 + (step == 2) + 0.5 * tanh(s["q_value"]))
            assert all(a["score"] <= d["score"] and a["q"] is not None for a in d["alternatives"])
            assert (s["estimated_saturation"] > 0) == (step == 2)
            assert (d["gate"] is None) == (step == 1)
            for x in d["exposure"]:
                assert 15 <= x["tau_seconds"] <= 3600
                assert x["contribution"] == pytest.approx(x["exposure"] * x["coefficient"])
            body = {
                "event_id": str(uuid4()),
                "recommendation_id": d["id"],
                "state_version": state["state_version"],
                "watch_ms": 20,
                "duration_ms": d["item"]["duration_ms"],
                "end_session": step == 2,
                "feedback": {"like": True, "save": True, "replays": 0},
            }
            result = client.post(path + "/feedback", json=body, headers=headers)
            assert result.status_code == 200
            state = result.json()
            assert state == client.post(path + "/feedback", json=body, headers=headers).json()
            assert len(state["history"]) == step
            assert state["history"][-1]["feedback"]["save"]
        assert state["status"] == "ended" and state["recommendation"] is None
        engine.dispose()
        with TestClient(app) as restarted:
            assert restarted.get(path + "/state", headers=headers).json() == state
        with engine.connect() as db:
            assert (
                db.scalar(select(func.count()).select_from(recs).where(recs.c.live_session_id == sid))
                == 2
            )
            assert (
                db.scalar(select(func.count()).select_from(events).where(events.c.live_session_id == sid))
                == 2
            )
            assert (
                db.scalar(
                    select(func.max(saturation.c.exposure)).where(saturation.c.recommendation_id.in_(ids))
                )
                > 0
            )
    finally:
        assert client.delete(path, headers=headers).status_code == 200
    with engine.connect() as db:
        for table, key in (
            (live, live.c.id),
            (events, events.c.live_session_id),
            (recs, recs.c.live_session_id),
        ):
            assert db.scalar(select(func.count()).select_from(table).where(key == sid)) == 0
        assert not db.scalar(select(saturation.c.id).where(saturation.c.recommendation_id.in_(ids)))


def test_unknown_model_unavailable_and_hidden_topic(client, monkeypatch):
    monkeypatch.setattr(feed.live_model, "ready", lambda: None)
    assert client.get(BASE + "/options").json()["experimental"] is None
    assert (
        client.post(BASE + "/session", json={"model_version": "invalid", "consent": True}).status_code
        == 503
    )
    s = client.post(
        BASE + "/session", json={"model_version": feed.live_model.RUN, "consent": True}
    ).json()
    headers = {"X-Session-Key": s["key"]}
    path = BASE + "/" + s["id"]
    try:
        first = s["recommendation"]
        assert first["provenance"] == feed.BASELINE and "Repli" in first["reason_codes"][-1]
        assert first["scores"]["q_value"] is None and not first["exposure"]
        topic = first["item"]["category_paths"][0][0]
        seen = set()
        while s["status"] == "active":
            d = s["recommendation"]
            if seen:
                assert d["item"]["category_paths"][0][0] != topic
            assert d["item"]["id"] not in seen
            seen.add(d["item"]["id"])
            payload = {
                "event_id": str(uuid4()),
                "recommendation_id": d["id"],
                "state_version": s["state_version"],
                "watch_ms": 0,
                "duration_ms": d["item"]["duration_ms"],
                "feedback": {"hide_topic": len(seen) == 1},
            }
            s = client.post(path + "/feedback", json=payload, headers=headers).json()
        assert len(s["history"]) == 1 + sum(
            c["category_paths"][0][0] != topic for c in client.get(API + "/videos").json()
        )
    finally:
        client.delete(path, headers=headers)
