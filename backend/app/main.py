"""RecLab service for loopback deployments only."""

import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException

from . import artifacts, dataset, jobs, live, replay, simulation
from .config import DATA, FINAL_REPORT, MODE, ORIGINS, REAL, engine


@asynccontextmanager
async def lifespan(app):
    live.live_model.ready()
    try:
        yield
    finally:
        engine.dispose()


app = FastAPI(title="RecLab AI", version="1.0.0", redoc_url=None, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ORIGINS,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-Session-Key"],
)
for module in (dataset, artifacts, simulation, live, jobs):
    app.include_router(module.router, prefix="/api/v1")
app.include_router(live.media)


def problem(request, status, message):
    return JSONResponse(
        {"code": f"HTTP_{status}", "message": message, "request_id": request.state.request_id},
        status_code=status,
    )


@app.middleware("http")
async def identify(request: Request, call_next):
    request.state.request_id = str(uuid.uuid4())
    if request.method in {"POST", "DELETE"} and request.headers.get("origin") not in [None, *ORIGINS]:
        return problem(request, 403, "Origine refusée")
    response = await call_next(request)
    response.headers["X-Request-ID"] = request.state.request_id
    if request.url.path.startswith("/api"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(HTTPException)
async def invalid(request: Request, exc: HTTPException):
    return problem(request, exc.status_code, str(exc.detail))


@app.exception_handler(RequestValidationError)
async def validation(request: Request, exc: RequestValidationError):
    return problem(request, 422, "Entrée invalide pour la requête")


@app.exception_handler(SQLAlchemyError)
async def unavailable(request: Request, exc: SQLAlchemyError):
    return problem(request, 503, "PostgreSQL indisponible ou migration requise")


@app.exception_handler(Exception)
async def unexpected(request: Request, exc: Exception):
    return problem(request, 500, "Erreur interne de traitement")


@app.get("/health")
def health():
    with engine.connect() as db:
        db.scalar(select(1))
        worker = jobs.worker_ready(db)
    panel = replay.panel()
    return {
        "status": "ok",
        "version": app.version,
        "mode": MODE,
        "replay": not REAL or panel is not None,
        "replay_contract": panel[0] if panel else None,
        "final_report": FINAL_REPORT,
        "contextual_reports": REAL,
        "worker": worker,
        "dataset_ready": (DATA / "split_manifest.json").exists(),
        "database": "postgresql",
    }
