"""Bounded local queue, consumed by a separate Python process."""

import json
import time
from datetime import timedelta
from typing import Literal

import psutil
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import Field
from sqlalchemy import func, select

from .artifacts import manifest, read
from .config import ART, DATA, MODE, REAL, engine, safe_file
from .live import Input, now
from .schema_v1 import checkpoints, metrics, runs, workers

router = APIRouter()


@router.get("/campaign")
def campaign():
    path = ART / "campaign.json"
    if not REAL or not path.exists():
        return {"state": "absent"}
    data = read(path)
    if data["state"] == "running":
        try:
            if psutil.Process(data["pid"]).create_time() != data["started"]:
                data["state"] = "interrupted"
        except psutil.Error:
            data["state"] = "interrupted"
    progress = safe_file(ART, "runs", data["run_id"], "progress.json")
    return {
        **{k: data[k] for k in ("run_id", "state", "jobs", "completed")},
        "current": read(progress) if progress.exists() else None,
    }


class Train(Input):
    model: Literal["E2", "E7"]
    seed: int = Field(default=42, ge=0, le=2**31 - 1)


class Evaluate(Input):
    runs: list[str] = Field(min_length=1, max_length=4)


def worker_ready(db):
    seen = db.scalar(select(workers.c.seen_at).where(workers.c.id == MODE))
    return bool(seen and now() - seen < timedelta(seconds=60))


def enqueue(cfg, seed):
    if REAL:
        raise HTTPException(403, "Calculs sur KuaiRec réservés à la CLI")
    split = DATA / "split_manifest.json"
    if not split.is_file():
        raise HTTPException(503, "Préparer la fixture avant le calcul")
    with engine.begin() as db:
        if not worker_ready(db):
            raise HTTPException(503, "Worker absent ou indisponible")
        db.scalar(select(func.pg_advisory_xact_lock(12031)))
        busy = db.scalar(
            select(func.count())
            .select_from(runs)
            .where(runs.c.status.in_(["queued", "running", "cancelling"]))
        )
        if busy >= 3:
            raise HTTPException(429, "File de calcul pleine")
        rid = db.scalar(
            runs.insert()
            .values(
                status="queued",
                seed=seed,
                config={**cfg, "dataset": MODE},
                dataset_manifest_hash=json.loads(split.read_text(encoding="utf8"))["data_hash"],
            )
            .returning(runs.c.id)
        )
        return {"run_id": rid}


@router.post("/training/start", status_code=202)
def start(data: Train):
    return enqueue({"model": data.model, "kind": "train"}, data.seed)


@router.post("/evaluation/start", status_code=202)
def evaluate(data: Evaluate):
    try:
        info = [manifest(key) for key in data.runs]
    except (KeyError, ValueError, OSError) as exc:
        raise HTTPException(503, "Run absent ou incompatible") from exc
    if len(set(data.runs)) != len(data.runs):
        raise HTTPException(422, "Run dupliqué")
    if len({m["seed"] for m in info}) != 1:
        raise HTTPException(422, "Sélectionner des modèles entraînés avec la même graine")
    return enqueue({"model": "Evaluation", "kind": "evaluate", "runs": data.runs}, info[0]["seed"])


def matching():
    return runs.c.config["dataset"].astext == MODE


def serialize(r):
    return {
        **{
            k: r[k]
            for k in (
                "id",
                "status",
                "seed",
                "progress",
                "error_summary",
                "started_at",
                "finished_at",
                "config",
            )
        },
        "model": r["config"]["model"],
    }


@router.get("/training")
def recent():
    with engine.connect() as db:
        result = db.execute(select(runs).where(matching()).order_by(runs.c.queued_at.desc()).limit(50))
        return [serialize(row) for row in result.mappings()]


def lookup(db, rid, lock=False):
    stmt = select(runs).where(matching(), runs.c.id == rid)
    row = db.execute(stmt.with_for_update() if lock else stmt).mappings().first()
    if not row:
        raise HTTPException(404, "Calcul introuvable")
    return row


@router.get("/training/{rid}")
def detail(rid: str):
    with engine.connect() as db:
        job = lookup(db, rid)
        rows = db.execute(select(checkpoints).where(checkpoints.c.run_id == rid)).mappings()
        return {**serialize(job), "checkpoints": [dict(r) for r in rows]}


@router.get("/training/{rid}/metrics")
def series(
    rid: str,
    cursor: int = Query(0, ge=0),
    name: str | None = None,
    limit: int = Query(200, ge=1, le=1000),
):
    with engine.connect() as db:
        lookup(db, rid)
        stmt = select(metrics).where(metrics.c.run_id == rid)
        if name is not None:
            stmt = stmt.where(metrics.c.name == name)
        rows = (
            db.execute(
                stmt.order_by(metrics.c.step, metrics.c.recorded_at, metrics.c.name)
                .offset(cursor)
                .limit(limit + 1)
            )
            .mappings()
            .all()
        )
        return {
            "items": [dict(r) for r in rows[:limit]],
            "next_cursor": cursor + limit if len(rows) > limit else None,
        }


@router.get("/training/{rid}/events")
def events(rid: str):
    detail(rid)

    def updates():
        while True:
            info = detail(rid)
            yield "data: " + json.dumps(info, default=str) + "\n\n"
            if info["status"] not in ("running", "queued", "cancelling"):
                break
            time.sleep(2)

    return StreamingResponse(updates(), media_type="text/event-stream")


@router.post("/training/{rid}/cancel")
def cancel(rid: str):
    with engine.begin() as db:
        row = lookup(db, rid, True)
        if row["status"] not in ("running", "queued"):
            raise HTTPException(409, "Ce calcul ne peut plus être annulé")
        change = (
            dict(status="cancelling")
            if row["status"] == "running"
            else dict(status="cancelled", finished_at=now())
        )
        db.execute(runs.update().where(runs.c.id == rid).values(**change))
        return serialize(lookup(db, rid))
