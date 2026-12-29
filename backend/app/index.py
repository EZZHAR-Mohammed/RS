"""Index completed CLI experiments without copying training data."""

from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from .artifacts import evaluation_rows, manifest
from .config import ART, MODE, engine
from .schema_v1 import evaluations, runs
from .worker import index_evaluation, index_training


def refresh():
    for file in sorted((ART / "runs").glob("*/manifest.json")):
        rid = file.parent.name
        try:
            info = manifest(rid)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        with engine.begin() as db:
            finished = datetime.fromtimestamp(file.stat().st_mtime, timezone.utc)
            cfg = {"model": info["model"], "kind": "train", "dataset": MODE, "source": "CLI"}
            if "origin" in info:
                cfg.update(
                    source=info["origin"]["provider"],
                    origin=info["origin"],
                    seconds=info["seconds"],
                    hardware=info["hardware"],
                    training=info["config"],
                )
            job = db.scalar(
                insert(runs)
                .values(
                    id=rid,
                    status="completed",
                    config=cfg,
                    seed=info["seed"],
                    dataset_manifest_hash=info["data_hash"],
                    finished_at=finished,
                    progress=1,
                    artifact_key=f"runs/{rid}",
                )
                .on_conflict_do_nothing()
                .returning(runs.c.id)
            )
            if job:
                index_training(db, rid, file.parent)
                db.execute(runs.update().where(runs.c.id == rid).values(progress=1))
                print("Indexed", rid, flush=True)
            elif "origin" in info:
                # Enrich only matching imports already indexed as generic CLI jobs.
                db.execute(
                    runs.update()
                    .where(
                        runs.c.id == rid,
                        runs.c.status == "completed",
                        runs.c.artifact_key == f"runs/{rid}",
                        runs.c.dataset_manifest_hash == info["data_hash"],
                        runs.c.seed == info["seed"],
                        runs.c.config["dataset"].astext == MODE,
                        runs.c.config["source"].astext == "CLI",
                    )
                    .values(config=cfg)
                )
    for file in sorted((ART / "exports").glob("*/results.json")):
        eid = file.parent.name
        if not evaluation_rows(eid):
            continue
        with engine.begin() as db:
            if not db.scalar(
                select(evaluations.c.id).where(evaluations.c.config["export_id"].astext == eid)
            ):
                index_evaluation(db, eid, file.parent)
                print("Indexed export", eid, flush=True)


if __name__ == "__main__":
    refresh()
