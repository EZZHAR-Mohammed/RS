"""Session-scoped Live service. The transaction includes both feedback and the next choice."""

import logging
import math
import secrets
from collections import Counter
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from hashlib import sha256
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import delete, select
from sqlalchemy.engine import Connection

from . import live_model
from .config import MEDIA, REAL, engine, safe_file
from .schema_v1 import events, live, recs, saturation, videos

router = APIRouter()
media = APIRouter()
BASELINE = "baseline-thématique-v1"
CONSENT = "films-v1" if REAL else "local-v1"
LOG = logging.getLogger(__name__)
HORIZON = 20


def now():
    return datetime.now(timezone.utc)


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_max_length=180)


class Session(Input):
    consent: bool
    preferences: list[str] = Field(default_factory=list, max_length=16)
    model_version: str = BASELINE


class Version(Input):
    state_version: int = Field(ge=1)


class Buttons(Input):
    like: bool = False
    dislike: bool = False
    save: bool = False
    ended: bool = False
    hide_topic: bool = False
    replays: int = Field(default=0, ge=0, le=10000)


class Feedback(Version):
    event_id: UUID
    recommendation_id: str
    watch_ms: int = Field(ge=0, le=86_400_000)
    duration_ms: int = Field(gt=0)
    feedback: Buttons
    end_session: bool = False


class Skip(Version):
    client_request_id: UUID


@lru_cache(64)
def verified(key: str, size: int, modified_ns: int, expected_hash: str) -> bool:
    return size <= 50_000_000 and sha256(safe_file(MEDIA, key).read_bytes()).hexdigest() == expected_hash


def available(row) -> bool:
    if row["source_url"].startswith("https://") != REAL:
        return False
    try:
        path = safe_file(MEDIA, row["storage_key"])
        stat = path.stat()
        return bool(
            path.is_file() and verified(row["storage_key"], stat.st_size, stat.st_mtime_ns, row["sha256"])
        )
    except (OSError, ValueError):
        return False


def card(row) -> dict:
    keep = (
        "id",
        "title",
        "description",
        "duration_ms",
        "category_paths",
        "author",
        "license_name",
        "source_url",
        "license_url",
        "attribution",
        "sha256",
    )
    return {
        **{key: row[key] for key in keep},
        "media_url": f"/media/{row['id']}/video",
        "thumbnail_url": f"/media/{row['id']}/cover",
        "has_audio": live_model.sources().get(row["id"], {}).get("sound", True) if REAL else False,
    }


def catalogue(db: Connection) -> list[dict]:
    rows = db.execute(
        select(videos).where(videos.c.status == "approved").order_by(videos.c.id)
    ).mappings()
    return [card(r) for r in rows if available(r)]


@router.get("/videos")
def clips():
    with engine.connect() as db:
        return catalogue(db)


@router.get("/feed/options")
def options():
    model = live_model.ready()
    return dict(
        baseline=BASELINE,
        mode="licensed" if REAL else "fixture",
        experimental=live_model.RUN if model else None,
        cold_support=model.cold["n"] if model else None,
    )


@media.get("/media/{clip_id}/{kind}")
def serve(clip_id: str, kind: str):
    with engine.connect() as db:
        row = (
            db.execute(select(videos).where(videos.c.id == clip_id, videos.c.status == "approved"))
            .mappings()
            .first()
        )
    if not row or kind not in ("cover", "video") or not available(row):
        raise HTTPException(404, "Clip absent ou non autorisé")
    path = safe_file(MEDIA, row["thumbnail_key" if kind == "cover" else "storage_key"])
    if not path.is_file():
        raise HTTPException(404, "Média absent")
    return FileResponse(
        path, headers={"Cache-Control": "private, max-age=600", "X-Content-Type-Options": "nosniff"}
    )


def session(db: Connection, sid: str, key: str):
    row = db.execute(select(live).where(live.c.id == sid).with_for_update()).mappings().first()
    if (
        not row
        or row["consent_version"] != CONSENT
        or not secrets.compare_digest(row["key_hash"], sha256(key.encode()).hexdigest())
    ):
        raise HTTPException(404, "Session introuvable")
    if row["expires_at"] <= now():
        raise HTTPException(410, "Session expirée")
    return row


def history(db: Connection, sid: str) -> list[dict]:
    stmt = (
        select(
            videos.c.title,
            videos.c.id,
            videos.c.category_paths,
            events.c.active_watch_ms.label("watch_ms"),
            events.c.raw_watch_ratio.label("watch_ratio"),
            events.c.feedback,
            recs.c.selected_at,
        )
        .join(events, events.c.demo_video_id == videos.c.id)
        .join(recs, recs.c.id == events.c.recommendation_id)
        .where(events.c.live_session_id == sid)
        .order_by(recs.c.step)
    )
    return [{**r, "topic": r["category_paths"][0][0]} for r in db.execute(stmt).mappings()]


def rank(candidates: list[dict], preferences: list[str], past: list[dict]) -> list[tuple]:
    """Interest and novelty overlay. No Q, no learned estimate; dislike excludes that item's family."""
    seen = {x["id"] for x in past}
    hidden = {x["topic"] for x in past if x["feedback"]["hide_topic"]}
    blocked = {
        tuple(path[:2])
        for x in past
        for path in x["category_paths"]
        if x["feedback"]["dislike"] and len(path) > 1
    }
    rejected = {x["topic"] for x in past if x["feedback"]["dislike"]}
    liked = {x["topic"] for x in past if x["feedback"]["like"]}
    count = Counter(x["topic"] for x in past)
    scored = []
    for item in candidates:
        topic = item["category_paths"][0][0]
        if item["id"] in seen or any(
            p[0] in hidden or tuple(p[:2]) in blocked for p in item["category_paths"]
        ):
            continue
        novelty = 1 / (1 + count[topic])
        score = novelty + 1.5 * (topic in preferences) + (topic in liked) - 3 * (topic in rejected)
        reasons = [f"{count[topic]} exposition(s) à « {topic} » dans la session"]
        if topic in preferences:
            reasons.append("Thème sélectionné")
        if topic in liked:
            reasons.append("Thème apprécié")
        if topic in rejected:
            reasons.append("Thème dépriorisé")
        scored.append((score, item, novelty, reasons))
    return sorted(scored, key=lambda x: (-x[0], x[1]["id"]))


def choose(db: Connection, row) -> None:
    sid = row["id"]
    past = history(db, sid)
    ranked = rank(catalogue(db), row["initial_preferences"], past)
    if not ranked or len(past) >= HORIZON:
        db.execute(live.update().where(live.c.id == sid).values(status="ended", ended_at=now()))
        return
    at = now()
    pred = {}
    model = None
    if row["model_version"] == live_model.RUN:
        model = live_model.ready()
        if model and all(model.matches(v) for _, v, *_ in ranked):
            try:
                pred = model.predict([v for _, v, *_ in ranked], past, at)
            except (RuntimeError, ValueError, KeyError, IndexError):
                LOG.warning("Inférence Live indisponible, classement thématique activé", exc_info=True)
                pred = {}
        if pred:
            ranked = [(s + 0.5 * math.tanh(pred[v["id"]]["q"]), v, n, why) for s, v, n, why in ranked]
            ranked.sort(key=lambda x: (-x[0], x[1]["id"]))
    score, item, novelty, reasons = ranked[0]
    version = live_model.RUN if pred else BASELINE
    if pred:
        reasons.append("Q du pilote et préférences explicites · transfert hors domaine")
    elif row["model_version"] != BASELINE:
        reasons.append("Repli thématique · modèle ou métadonnées incompatibles")
    diag = pred.get(item["id"], {})
    alternatives = [
        {"id": v["id"], "title": v["title"], "score": s, "q": pred.get(v["id"], {}).get("q")}
        for s, v, *_ in ranked[1:4]
    ]
    rid = db.scalar(
        recs.insert()
        .values(
            live_session_id=sid,
            step=len(past) + 1,
            candidate_namespace="live",
            candidate_ref=item["id"],
            candidate_demo_id=item["id"],
            model_version=version,
            selected_at=at,
            score_q=diag.get("q"),
            predicted_watch=diag.get("prediction"),
            predicted_saturation=diag.get("penalty"),
            diversity=novelty,
            reason_codes=reasons,
            provenance=version,
            diagnostics={
                "alternatives": alternatives,
                "score": score,
                "item": item,
                "windows": {k: model.cfg[k] for k in ("short", "long")} if pred and model else None,
                "gate": diag.get("gate"),
                "exposure": diag.get("exposure", []),
                "ood": REAL,
            },
        )
        .returning(recs.c.id)
    )
    for node in diag.get("exposure", []):
        db.execute(
            saturation.insert().values(
                recommendation_id=rid,
                category_level=node["level"],
                category_ref=node["category"],
                exposure=node["exposure"],
                tau_seconds=node["tau_seconds"],
                coefficient=node["coefficient"],
                contribution=node["contribution"],
            )
        )


def latest(db: Connection, sid: str):
    return (
        db.execute(
            select(recs).where(recs.c.live_session_id == sid).order_by(recs.c.step.desc()).limit(1)
        )
        .mappings()
        .first()
    )


def snapshot(db: Connection, sid: str) -> dict:
    row = db.execute(select(live).where(live.c.id == sid)).mappings().one()
    r = latest(db, sid) if row["status"] == "active" else None
    decision = None
    if r:
        decision = {
            **r["diagnostics"],
            "id": r["id"],
            "step": r["step"],
            "reason_codes": r["reason_codes"],
            "provenance": r["provenance"],
            "scores": {
                "q_value": r["score_q"],
                "estimated_saturation": r["predicted_saturation"],
                "predicted_watch_ratio": r["predicted_watch"],
                "diversity": r["diversity"],
            },
        }
    return {
        "id": sid,
        "state_version": row["state_version"],
        "status": row["status"],
        "history": history(db, sid),
        "expires_at": row["expires_at"],
        "recommendation": decision,
    }


@router.post("/feed/session")
def start(data: Session):
    if not data.consent:
        raise HTTPException(403, "Consentement requis")
    if data.model_version != BASELINE and not (REAL and data.model_version == live_model.RUN):
        raise HTTPException(503, "Aucun checkpoint Research validé pour ces clips")
    key = secrets.token_urlsafe(32)
    with engine.begin() as db:
        db.execute(delete(live).where(live.c.expires_at <= now()))
        topics = {v["category_paths"][0][0] for v in catalogue(db)}
        if not topics:
            raise HTTPException(503, "Aucun clip vérifié disponible")
        if not set(data.preferences) <= topics:
            raise HTTPException(422, "Thème inconnu")
        row = (
            db.execute(
                live.insert()
                .values(
                    key_hash=sha256(key.encode()).hexdigest(),
                    model_version=data.model_version,
                    initial_preferences=data.preferences,
                    consent_version=CONSENT,
                    status="active",
                    expires_at=now() + timedelta(hours=24),
                )
                .returning(live)
            )
            .mappings()
            .one()
        )
        choose(db, row)
        return {**snapshot(db, row["id"]), "key": key}


@router.get("/feed/{sid}/state")
def state(sid: str, x_session_key: str = Header("")):
    with engine.begin() as db:
        session(db, sid, x_session_key)
        return snapshot(db, sid)


@router.post("/feed/{sid}/next")
@router.post("/feed/{sid}/feedback")
def record(sid: str, data: Feedback | Skip, x_session_key: str = Header("")):
    with engine.begin() as db:
        row = session(db, sid, x_session_key)
        event_id = str(data.event_id if isinstance(data, Feedback) else data.client_request_id)
        if db.scalar(
            select(events.c.id).where(events.c.live_session_id == sid, events.c.event_id == event_id)
        ):
            return snapshot(db, sid)
        if row["status"] != "active" or row["state_version"] != data.state_version:
            raise HTTPException(409, "État obsolète ou session terminée")
        prev = latest(db, sid)
        duration = prev["diagnostics"]["item"]["duration_ms"]
        if isinstance(data, Skip):
            data = Feedback(
                event_id=data.client_request_id,
                state_version=data.state_version,
                recommendation_id=prev["id"],
                duration_ms=duration,
                watch_ms=0,
                feedback=Buttons(),
            )
        if prev["id"] != data.recommendation_id:
            raise HTTPException(409, "Mauvaise recommandation")
        if data.feedback.like and data.feedback.dislike:
            raise HTTPException(422, "Réactions incompatibles")
        if (
            data.duration_ms != duration
            or data.watch_ms > (now() - prev["selected_at"]).total_seconds() * 1000 + 2000
        ):
            raise HTTPException(422, "Temps de lecture incohérent")
        db.execute(
            events.insert().values(
                live_session_id=sid,
                recommendation_id=prev["id"],
                demo_video_id=prev["candidate_ref"],
                event_id=event_id,
                event_type="ended" if data.feedback.ended else ("stop" if data.end_session else "skip"),
                active_watch_ms=data.watch_ms,
                duration_ms=duration,
                raw_watch_ratio=data.watch_ms / duration,
                feedback=data.feedback.model_dump(),
            )
        )
        updates = {"state_version": live.c.state_version + 1}
        if data.end_session:
            updates.update(status="ended", ended_at=now())
        db.execute(live.update().where(live.c.id == sid).values(**updates))
        if not data.end_session:
            choose(db, row)
        return snapshot(db, sid)


@router.post("/feed/{sid}/end")
def end(sid: str, data: Version, x_session_key: str = Header("")):
    with engine.begin() as db:
        row = session(db, sid, x_session_key)
        if row["status"] == "active":
            if row["state_version"] != data.state_version:
                raise HTTPException(409, "Version incorrecte")
            db.execute(
                live.update()
                .where(live.c.id == sid)
                .values(status="ended", ended_at=now(), state_version=live.c.state_version + 1)
            )
        return snapshot(db, sid)


@router.delete("/feed/{sid}")
def remove(sid: str, x_session_key: str = Header("")):
    with engine.begin() as db:
        session(db, sid, x_session_key)
        db.execute(delete(live).where(live.c.id == sid))
    return {"deleted": True}
