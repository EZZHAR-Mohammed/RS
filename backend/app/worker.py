"""Single local worker. Database leases, bounded presets, subprocess isolation."""

import json
import math
import subprocess
import sys
import time
from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert

from .artifacts import checksum, evaluation_rows, manifest
from .config import ART, MODE, ROOT, engine, safe_file
from .jobs import lookup, matching
from .live import now
from .schema_v1 import checkpoints, evaluations, live, metrics, models, results, runs, sims, workers
from .simulation import advance


def heartbeat(db, rid=None):
    values = {"job": rid, "seen_at": now()}
    db.execute(
        insert(workers)
        .values(id=MODE, **values)
        .on_conflict_do_update(index_elements=["id"], set_=values)
    )


def claim():
    with engine.begin() as db:
        heartbeat(db)
        row = (
            db.execute(
                select(runs)
                .where(matching(), runs.c.status == "queued")
                .order_by(runs.c.queued_at)
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            .mappings()
            .first()
        )
        if not row:
            return None
        db.execute(runs.update().where(runs.c.id == row["id"]).values(status="running", started_at=now()))
        return row


def ingest(db, rid, path):
    log = path / "logs.jsonl"
    if not log.is_file():
        return []
    records = []
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            x = json.loads(line)
        except ValueError:
            continue  # incomplete append, retry next poll
        if "epoch" not in x or "value" not in x:
            continue
        records.append(x)
        for k in ("value", "td", "cql", "mae", "base_mae", "bias", "seconds", "samples_per_second"):
            value = x.get(k)
            if isinstance(value, (int, float)) and math.isfinite(value):
                stmt = insert(metrics).values(
                    run_id=rid,
                    step=x["step"],
                    epoch=x["epoch"],
                    split=x["split"],
                    name=x["name"] if k == "value" else k,
                    value=value,
                )
                db.execute(stmt.on_conflict_do_nothing())
    if records:
        db.execute(runs.update().where(runs.c.id == rid).values(progress=records[-1].get("progress", 0)))
    return records


def index_training(db, rid, path):
    info = manifest(rid)
    records = ingest(db, rid, path)
    if not records:
        raise ValueError("Métriques absentes")
    stmt = insert(models).values(
        name=info["model"],
        architecture=info["architecture"],
        version=rid,
        status="trained",
        feature_contract_version=info["feature_hash"],
        config_hash=info["config_hash"],
    )
    db.execute(stmt.on_conflict_do_nothing())
    model = db.scalar(select(models.c.id).where(models.c.name == info["model"], models.c.version == rid))
    db.execute(runs.update().where(runs.c.id == rid).values(model_id=model))
    last = records[-1]
    best = min((r for r in records if r["stage"] == last["stage"] and r["split"]=="val"), key=lambda r: r["value"])
    for name, record in (("best", best), ("last", last)):
        file = path / f"checkpoint_{name}.pt"
        db.execute(
            insert(checkpoints)
            .values(
                run_id=rid,
                key=str(file.relative_to(ART).as_posix()),
                sha256=checksum(file),
                epoch=record["epoch"],
                metric_name=record["name"],
                metric_value=record["value"],
                is_best=name == "best",
            )
            .on_conflict_do_nothing()
        )


def index_evaluation(db, rid, path):
    rows = evaluation_rows(rid)
    if not rows or not (path / "traces.jsonl").is_file():
        raise ValueError("Résultats ou traces absents")
    entries = {}
    for row in rows:
        key = (row["run_id"], row["mode"], row["seed"])
        if key not in entries:
            model = db.scalar(select(models.c.id).where(models.c.version == row["run_id"]))
            entries[key] = db.scalar(
                evaluations.insert()
                .values(
                    id=str(uuid4()),
                    model_id=model,
                    protocol_hash=row["protocol_hash"],
                    split=row["split"],
                    simulator=row["simulator"],
                    seed=row["seed"],
                    config={"export_id": rid, "run_id": row["run_id"], "dataset": MODE},
                    status="completed",
                    finished_at=now(),
                    trace_artifact=f"exports/{rid}/traces.jsonl",
                )
                .returning(evaluations.c.id)
            )
        db.execute(
            results.insert().values(
                evaluation_run_id=entries[key],
                metric_name=row["metric"],
                metric_value=row["value"],
                lower_ci=row["lower_ci"],
                upper_ci=row["upper_ci"],
                n=row["n"],
                group_key=row["model"],
                details=row,
            )
        )


def execute(row):
    rid = row["id"]
    cfg = row["config"]
    kind = cfg["kind"]
    if MODE != "fixture" or kind not in ("train", "evaluate"):
        raise ValueError("Preset non autorisé")
    path = safe_file(ART, "runs" if kind == "train" else "exports", rid)
    cmd = [sys.executable, "-m", "ai_engine.rec_lab.cli", kind]
    if kind == "train":
        cmd += ["--model", cfg["model"], "--seed", str(row["seed"]), "--run-id", rid]
    else:
        cmd += ["--runs", *cfg["runs"], "--output", rid]
    logs = ART / "jobs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / (rid + ".log")).open("xb") as output:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                with engine.begin() as db:
                    heartbeat(db, rid)
                    if lookup(db, rid)["status"] == "cancelling":
                        if kind == "evaluate":
                            proc.terminate()
                        elif path.is_dir():
                            (path / "cancel.flag").touch()
                    if kind == "train":
                        ingest(db, rid, path)
                time.sleep(1)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)
    with engine.begin() as db:
        row = lookup(db, rid, True)
        changes = dict(finished_at=now())
        if row["status"] == "cancelling":
            changes.update(status="cancelled")
        elif proc.returncode:
            changes.update(
                status="failed",
                error_summary=f"Calcul interrompu ({proc.returncode}). Consulter jobs/{rid}.log",
            )
        else:
            (index_training if kind == "train" else index_evaluation)(db, rid, path)
            changes.update(status="completed", progress=1, artifact_key=path.relative_to(ART).as_posix())
        db.execute(runs.update().where(runs.c.id == rid).values(**changes))


def simulation_step():
    with engine.connect() as db:
        row = (
            db.execute(
                select(sims)
                .where(sims.c.dataset_version == MODE, sims.c.status == "running")
                .order_by(sims.c.started_at)
                .limit(1)
            )
            .mappings()
            .first()
        )
    if not row:
        return False
    try:
        advance(row["id"], row["state_version"], True)
    except Exception as exc:
        if not isinstance(exc, HTTPException) or exc.status_code != 409:
            with engine.begin() as db:
                db.execute(
                    sims.update()
                    .where(sims.c.id == row["id"], sims.c.status == "running")
                    .values(status="failed")
                )
            print(json.dumps({"simulation": row["id"], "error": type(exc).__name__}), flush=True)
    return True


def main():
    with engine.connect() as lease:
        if not lease.scalar(select(func.pg_try_advisory_lock(12032 if MODE == "fixture" else 12033))):
            raise SystemExit("Un worker est déjà actif pour ce mode")
        lease.commit()
        with engine.begin() as db:
            db.execute(
                runs.update()
                .where(matching(), runs.c.status.in_(["running", "cancelling"]))
                .values(
                    status="failed", finished_at=now(), error_summary="Interruption précédente du worker"
                )
            )
        last_clean = 0
        while True:
            if time.monotonic() - last_clean >= 60:
                with engine.begin() as db:
                    db.execute(delete(live).where(live.c.expires_at <= now()))
                last_clean = time.monotonic()
            job = claim()
            if job:
                try:
                    execute(job)
                except Exception as exc:
                    print(json.dumps({"job": job["id"], "error": type(exc).__name__}), flush=True)
                    with engine.begin() as db:
                        db.execute(
                            runs.update()
                            .where(runs.c.id == job["id"])
                            .values(
                                status="failed",
                                error_summary=f"Calcul ou artefacts invalides ({type(exc).__name__})",
                                finished_at=now(),
                            )
                        )
            elif not simulation_step():
                time.sleep(2)


if __name__ == "__main__":
    main()
