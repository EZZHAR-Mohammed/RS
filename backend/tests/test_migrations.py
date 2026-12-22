"""Exercise the actual migration on an empty PostgreSQL schema in a rollback-only transaction."""

from contextlib import nullcontext
from types import SimpleNamespace
from uuid import uuid4

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect, text

from backend.app import config
from backend.app.schema_v1 import metadata


def test_migrate_empty_schema(monkeypatch):
    schema = "fixture_" + uuid4().hex
    with config.engine.connect() as conn:
        tx = conn.begin()
        try:
            conn.exec_driver_sql(f"CREATE SCHEMA {schema}")
            conn.exec_driver_sql(f"SET LOCAL search_path TO {schema}")
            assert inspect(conn).get_table_names(schema=schema) == []
            monkeypatch.setattr(config, "engine", SimpleNamespace(begin=lambda: nullcontext(conn)))
            cfg = Config("backend/alembic.ini")
            command.upgrade(cfg, "head")
            command.upgrade(cfg, "head")
            assert conn.scalar(text("SELECT version_num FROM alembic_version")) == "0001"
            assert set(inspect(conn).get_table_names(schema=schema)) == set(metadata.tables) | {
                "alembic_version"
            }
        finally:
            tx.rollback()
        assert not inspect(conn).has_schema(schema)
