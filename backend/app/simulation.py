"""Synchronized Research simulation. Only the inference bridge can look up a chosen label."""

from threading import Lock
from typing import Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import Field
from sqlalchemy import select

from . import replay
from .artifacts import ABLATIONS, list_models
from .config import MODE, REAL, engine
from .dataset import supported_user
from .live import Input, Version
from .schema_v1 import recs, saturation, sims

router = APIRouter()
inference_lock = Lock()


class Simulation(Input):
    user_id: int = Field(ge=0)
    models: list[str] = Field(min_length=1, max_length=5)
    horizon: int = Field(default=20, ge=1, le=20)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    mode: Literal["replay", "contextual"] = "replay"
    cohort: Literal["colab"] | None = None


def contextual_judge(
    models: list[str], seed: int, ready: list[dict], cohort: str | None = None
) -> str | None:
    """A full-data comparison shares the independent E2 judge for its training seed."""
    if cohort is None and not any(r.removeprefix("greedy:").startswith("colab-full-") for r in models):
        return None
    cohort_runs = {
        m["model"]: m["id"]
        for m in ready
        if m["ready"]
        and m.get("provider") == "Colab"
        and m["seed"] == seed
        and m["model"] in ABLATIONS
    }
    if not {"E2", "E7"} <= cohort_runs.keys() or not set(models) <= {
        *cohort_runs.values(),
        "greedy:" + cohort_runs["E2"],
        "popularity",
    }:
        raise HTTPException(422, "Choisir les modèles Colab de la même graine que la simulation")
    return cohort_runs["E2"]


def load(db, sid, lock=False):
    stmt = select(sims).where(sims.c.id == sid, sims.c.dataset_version == MODE)
    row = db.execute(stmt.with_for_update() if lock else stmt).mappings().first()
    if not row:
        raise HTTPException(404, "Simulation introuvable")
    return row


def snapshot(db, row):
    result = {
        k: row[k] for k in ("id", "state_version", "current_step", "horizon", "mode", "seed", "status")
    }
    result.update(
        user_id=row["kuai_user_ref"], dataset=MODE, policies={key: [] for key in row["config"]["models"]}
    )
    for rec in db.execute(
        select(recs).where(recs.c.simulation_id == row["id"]).order_by(recs.c.step)
    ).mappings():
        result["policies"][rec["model_version"]].append(
            {**rec["diagnostics"], "recommendation_id": rec["id"]}
        )
    return result


@router.post("/simulations")
def start(data: Simulation):
    judge = None
    if data.cohort is not None and (not REAL or data.mode != "contextual"):
        raise HTTPException(422, "La cohorte Colab concerne le simulateur contextuel KuaiRec")
    if REAL and data.mode == "replay":
        replay.validate(data.user_id, data.seed, data.models, data.horizon)
    else:
        available = list_models()
        allowed = {m["id"] for m in available if m["ready"]}
        if not set(data.models) <= allowed or len(set(data.models)) != len(data.models):
            raise HTTPException(503, "Modèle indisponible ou dupliqué")
        if REAL and data.mode == "contextual":
            judge = contextual_judge(data.models, data.seed, available, data.cohort)
        if not supported_user(data.user_id):
            raise HTTPException(422, "Profil non pris en charge par le protocole")
    with engine.begin() as db:
        row = (
            db.execute(
                sims.insert()
                .values(
                    dataset_version=MODE,
                    mode=data.mode,
                    kuai_user_ref=data.user_id,
                    horizon=data.horizon,
                    seed=data.seed,
                    config={"models": data.models, "judge": judge},
                    status="active",
                )
                .returning(sims)
            )
            .mappings()
            .one()
        )
        return snapshot(db, row)


@router.get("/simulations/{sid}")
def get(sid: str):
    with engine.connect() as db:
        return snapshot(db, load(db, sid))


def status(db, sid, current, expected, target):
    row = load(db, sid, True)
    if REAL and row["mode"] == "replay" and target == "running":
        replay.validate(row["kuai_user_ref"], row["seed"], row["config"]["models"], row["horizon"])
    if row["status"] != expected or row["state_version"] != current:
        raise HTTPException(409, "État de simulation obsolète")
    row = (
        db.execute(
            sims.update()
            .where(sims.c.id == sid)
            .values(status=target, state_version=current + 1)
            .returning(sims)
        )
        .mappings()
        .one()
    )
    return snapshot(db, row)


@router.post("/simulations/{sid}/run", status_code=202)
def run(sid: str, data: Version):
    with engine.begin() as db:
        return status(db, sid, data.state_version, "active", "running")


@router.post("/simulations/{sid}/cancel")
def cancel(sid: str, data: Version):
    with engine.begin() as db:
        return status(db, sid, data.state_version, "running", "active")


@router.post("/simulations/{sid}/step")
def step(sid: str, data: Version):
    return advance(sid, data.state_version, False)


def advance(sid: str, version: int, worker: bool):
    with engine.begin() as db:
        row = load(db, sid, True)
        if REAL and row["mode"] == "replay":
            replay.validate(row["kuai_user_ref"], row["seed"], row["config"]["models"], row["horizon"])
        if row["state_version"] != version or row["status"] != ("running" if worker else "active"):
            raise HTTPException(409, "État de simulation obsolète")
        state = snapshot(db, row)
        next_step = row["current_step"] + 1
        decisions = {}
        try:
            with inference_lock:
                from ai_engine.rec_lab.bridge import decide

                for model, hist in state["policies"].items():
                    decision = decide(
                        REAL,
                        model,
                        row["kuai_user_ref"],
                        hist,
                        row["seed"],
                        row["mode"],
                        judge_run=row["config"].get("judge"),
                    )
                    if decision is None:
                        break
                    decisions[model] = decision
        except (ImportError, ValueError, KeyError, OSError, RuntimeError) as exc:
            raise HTTPException(503, "Simulateur ou artefact non disponible pour ce profil") from exc
        exhausted = len(decisions) != len(state["policies"])
        if not exhausted:
            for model, r in decisions.items():
                rec_id = db.scalar(
                    recs.insert()
                    .values(
                        simulation_id=sid,
                        step=next_step,
                        candidate_namespace=MODE,
                        candidate_ref=str(r["video_id"]),
                        model_version=model,
                        score_q=r.get("q"),
                        predicted_watch=r.get("predicted_watch"),
                        diversity=r.get("diversity"),
                        predicted_saturation=r.get("saturation"),
                        reason_codes=[],
                        provenance=str(r["source"]),
                        diagnostics=r,
                    )
                    .returning(recs.c.id)
                )
                for item in r.get("exposure") or []:
                    db.execute(
                        saturation.insert().values(
                            recommendation_id=rec_id,
                            category_level=str(item["level"]),
                            category_ref=str(item["category"]),
                            exposure=item["exposure"],
                            tau_seconds=item.get("tau_seconds"),
                            coefficient=item.get("coefficient"),
                            contribution=item.get("contribution"),
                        )
                    )
        done = exhausted or next_step >= row["horizon"]
        updated = (
            db.execute(
                sims.update()
                .where(sims.c.id == sid)
                .values(
                    current_step=row["current_step"] if exhausted else next_step,
                    state_version=version + 1,
                    status="ended" if done else row["status"],
                )
                .returning(sims)
            )
            .mappings()
            .one()
        )
        return snapshot(db, updated)


@router.get("/recommendations")
def recent(limit: int = Query(50, ge=1, le=100)):
    with engine.connect() as db:
        result = db.execute(
            select(recs)
            .where(recs.c.candidate_namespace == MODE)
            .order_by(recs.c.selected_at.desc(), recs.c.id)
            .limit(limit)
        ).mappings()
        return [
            {
                "id": r["id"],
                "model": r["model_version"],
                "step": r["step"],
                "title": r["diagnostics"]["title"],
            }
            for r in result
        ]


@router.get("/recommendations/{rid}/explanation")
def explanation(rid: str):
    with engine.connect() as db:
        row = (
            db.execute(select(recs).where(recs.c.id == rid, recs.c.candidate_namespace == MODE))
            .mappings()
            .first()
        )
        if not row:
            raise HTTPException(404, "Décision de recherche introuvable")
        return {
            **row["diagnostics"],
            "recommendation_id": rid,
            "model": row["model_version"],
            "step": row["step"],
        }
