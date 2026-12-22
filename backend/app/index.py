"""Index completed CLI experiments without copying training data."""
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from .artifacts import evaluation_rows, manifest
from .config import ART, MODE, engine
from .schema_v1 import evaluations, runs
from .worker import index_evaluation, index_training


def refresh():
    for file in sorted((ART/"runs").glob("*/manifest.json")):
        rid=file.parent.name
        try:
            info=manifest(rid)
        except (OSError,ValueError,KeyError,TypeError):
            continue
        with engine.begin() as db:
            finished=datetime.fromtimestamp(file.stat().st_mtime,timezone.utc)
            job=db.scalar(insert(runs).values(id=rid,status="completed",
                config={"model":info["model"],"kind":"train","dataset":MODE,"source":"CLI"},
                seed=info["seed"],dataset_manifest_hash=info["data_hash"],
                finished_at=finished,progress=1,artifact_key=f"runs/{rid}").on_conflict_do_nothing().returning(runs.c.id))
            if job:
                index_training(db,rid,file.parent)
                db.execute(runs.update().where(runs.c.id==rid).values(progress=1))
                print("Indexed",rid,flush=True)
    for file in sorted((ART/"exports").glob("*/results.json")):
        eid=file.parent.name
        if not evaluation_rows(eid):
            continue
        with engine.begin() as db:
            if not db.scalar(select(evaluations.c.id).where(evaluations.c.config["export_id"].astext==eid)):
                index_evaluation(db,eid,file.parent)
                print("Indexed export",eid,flush=True)


if __name__=="__main__":
    refresh()
