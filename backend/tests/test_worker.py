"""Opt-in end-to-end worker check. Persists two technical runs and one fixture evaluation."""
import os
import time

import pytest
from fastapi.testclient import TestClient

from backend.app.config import MODE, engine
from backend.app.main import app
from backend.app.schema_v1 import sims

API="/api/v1"
pytestmark=pytest.mark.skipif(os.getenv("TEST_WORKER")!="1" or MODE!="fixture",
                            reason="Lancer le worker puis définir TEST_WORKER=1")


def wait(client,run_id,target,timeout=180):
    start=time.monotonic()
    while time.monotonic()-start<timeout:
        info=client.get(f"{API}/training/{run_id}").json()
        if info["status"] in target:
            return info
        assert info["status"] in ("queued","running","cancelling"),info
        time.sleep(0.75)
    raise AssertionError("Délai de validation du worker dépassé")


def test_queue():
    with TestClient(app) as c:
        assert c.get("/health").json()["worker"]
        run=c.post(API+"/training/start",json={"model":"E7","seed":42})
        assert run.status_code==202,run.text
        rid=run.json()["run_id"]
        print("Entraînement",rid,flush=True)
        second=c.post(API+"/training/start",json={"model":"E2","seed":42}).json()["run_id"]
        assert c.post(f"{API}/training/{second}/cancel").status_code==200
        wait(c,second,["cancelled"])
        info=wait(c,rid,["completed"])
        assert info["progress"]==1 and len(info["checkpoints"])==2
        assert "completed" in c.get(f"{API}/training/{rid}/events").text
        series=c.get(f"{API}/training/{rid}/metrics").json()
        assert {p["name"] for p in series["items"]}>={"td","cql","cql_loss"}
        eval_id=c.post(API+"/evaluation/start",json={"runs":["demo-cql",rid]}).json()["run_id"]
        print("Évaluation",eval_id,flush=True)
        wait(c,eval_id,["completed"])
        rows=c.get(API+"/evaluation/compare").json()
        assert any(r["run_id"]==rid and r["export_id"]==eval_id and r["metric"]=="ILD" for r in rows)


def test_background_simulation():
    with TestClient(app) as c:
        assert c.get("/health").json()["worker"]
        start=c.post(API+"/simulations",json={"models":["demo-cql","demo-ahsa"],"user_id":0,"seed":42,"horizon":2}).json()
        sid=start["id"]
        route=API+"/simulations/"+sid
        try:
            queued=c.post(route+"/run",json={"state_version":start["state_version"]})
            assert queued.status_code==202
            timeout=time.monotonic()+120
            while time.monotonic()<timeout:
                state=c.get(route).json()
                if state["status"]!="running":
                    break
                time.sleep(1)
            assert state["current_step"]==2 and state["status"]=="ended",state
        finally:
            with engine.begin() as db:
                db.execute(sims.delete().where(sims.c.id==sid))
