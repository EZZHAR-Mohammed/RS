"""Immutable initial PostgreSQL schema. Keep this module pinned for migration 0001."""

from uuid import uuid4

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    func,
)
from sqlalchemy import CheckConstraint as Check
from sqlalchemy import UniqueConstraint as Unique
from sqlalchemy.dialects.postgresql import JSONB

metadata = MetaData()
UTC = DateTime(timezone=True)


def field(name, kind=String, optional=False, **kwargs):
    return Column(name, kind, nullable=optional, **kwargs)


def timestamp(name="created_at"):
    return field(name, UTC, server_default=func.now(), index=True)


def fk(name, table, optional=False, delete="RESTRICT"):
    return Column(name, String, ForeignKey(table + ".id", ondelete=delete), nullable=optional, index=True)


def table(name, *cols):
    return Table(
        name, metadata, Column("id", String, primary_key=True, default=lambda: str(uuid4())), *cols
    )


accounts = table(
    "accounts",
    field("email", optional=True, unique=True),
    field("password_hash", optional=True),
    field("role"),
    timestamp(),
)
videos = table(
    "demo_videos",
    field("title"),
    field("description", Text),
    field("category_paths", JSONB),
    field("duration_ms", Integer),
    Check("duration_ms > 0"),
    field("storage_key", unique=True),
    field("thumbnail_key"),
    field("source_url"),
    field("author"),
    field("license_name"),
    field("license_url"),
    field("attribution"),
    field("rights_verified_at", UTC),
    field("status", index=True),
    field("sha256"),
    timestamp(),
)
embeddings = table(
    "video_embeddings",
    fk("demo_video_id", "demo_videos"),
    field("encoder_version"),
    field("taxonomy_version"),
    field("artifact_key"),
    timestamp(),
    Unique("demo_video_id", "encoder_version", "taxonomy_version"),
)
models = table(
    "models",
    field("name"),
    field("architecture", JSONB),
    field("version"),
    field("status"),
    field("feature_contract_version"),
    field("config_hash"),
    timestamp(),
    Unique("name", "version"),
)
runs = table(
    "training_runs",
    fk("model_id", "models", True),
    field("status", index=True),
    field("config", JSONB),
    field("seed", Integer),
    field("dataset_manifest_hash", optional=True),
    timestamp("queued_at"),
    field("started_at", UTC, True),
    field("finished_at", UTC, True),
    field("progress", Float, default=0),
    field("artifact_key", optional=True),
    field("error_summary", optional=True),
    Check("progress BETWEEN 0 AND 1"),
    Check("status IN ('queued','running','completed','cancelling','cancelled','failed')"),
    Check("status != 'completed' OR artifact_key IS NOT NULL"),
)
metrics = table(
    "training_metrics",
    fk("run_id", "training_runs"),
    field("split"),
    field("step", Integer),
    field("epoch", Integer),
    field("name"),
    field("value", Float),
    Check("value > '-Infinity'::float AND value < 'Infinity'::float"),
    timestamp("recorded_at"),
    Unique("run_id", "split", "step", "name"),
)
checkpoints = table(
    "checkpoints",
    fk("run_id", "training_runs"),
    field("key"),
    field("sha256"),
    field("epoch", Integer),
    field("metric_name"),
    field("metric_value", Float),
    field("is_best", Boolean),
    timestamp(),
    Unique("run_id", "key"),
)
live = table(
    "live_sessions",
    fk("account_id", "accounts", True),
    fk("model_id", "models", True),
    field("key_hash"),
    field("model_version"),
    field("initial_preferences", JSONB),
    timestamp("started_at"),
    field("ended_at", UTC, True),
    field("consent_version"),
    field("status", index=True),
    field("state_version", Integer, default=1),
    field("expires_at", UTC, index=True),
)
sims = table(
    "simulations",
    fk("model_id", "models", True),
    field("dataset_version"),
    field("mode"),
    field("kuai_user_ref", Integer),
    field("current_step", Integer, default=0),
    field("horizon", Integer),
    field("seed", Integer),
    field("config", JSONB),
    field("status", index=True),
    timestamp("started_at"),
    field("state_version", Integer, default=1),
    Check("horizon BETWEEN 1 AND 20"),
)
recs = table(
    "recommendations",
    fk("live_session_id", "live_sessions", True, "CASCADE"),
    fk("simulation_id", "simulations", True, "CASCADE"),
    field("step", Integer),
    field("candidate_namespace"),
    field("candidate_ref"),
    fk("candidate_demo_id", "demo_videos", True),
    field("model_version"),
    field("score_q", Float, True),
    field("predicted_watch", Float, True),
    field("diversity", Float, True),
    field("predicted_saturation", Float, True),
    field("reason_codes", JSONB),
    field("provenance"),
    field("diagnostics", JSONB),
    timestamp("selected_at"),
    Check("(live_session_id IS NOT NULL) <> (simulation_id IS NOT NULL)"),
    Check("(candidate_namespace = 'live') = (live_session_id IS NOT NULL)"),
    Unique("live_session_id", "step"),
    Unique("simulation_id", "model_version", "step"),
)
events = table(
    "live_interactions",
    fk("live_session_id", "live_sessions", delete="CASCADE"),
    fk("recommendation_id", "recommendations", delete="CASCADE"),
    fk("demo_video_id", "demo_videos"),
    field("event_id"),
    field("event_type"),
    timestamp("event_time"),
    field("active_watch_ms", Integer),
    field("duration_ms", Integer),
    field("raw_watch_ratio", Float),
    field("feedback", JSONB),
    Check("active_watch_ms >= 0 AND duration_ms > 0"),
    Unique("live_session_id", "event_id"),
    Unique("recommendation_id"),
)
saturation = table(
    "saturation_scores",
    fk("recommendation_id", "recommendations", delete="CASCADE"),
    field("category_level"),
    field("category_ref"),
    field("exposure", Float),
    field("tau_seconds", Float, True),
    field("coefficient", Float, True),
    field("contribution", Float, True),
)
evaluations = table(
    "evaluation_runs",
    field("protocol_hash"),
    fk("model_id", "models", True),
    field("split"),
    field("simulator"),
    field("seed", Integer),
    field("config", JSONB),
    field("status", index=True),
    field("trace_artifact"),
    timestamp("started_at"),
    field("finished_at", UTC, True),
)
results = table(
    "evaluation_results",
    fk("evaluation_run_id", "evaluation_runs"),
    field("metric_name"),
    field("metric_value", Float, True),
    field("lower_ci", Float, True),
    field("upper_ci", Float, True),
    field("n", Integer, True),
    field("unit", optional=True),
    field("group_key"),
    field("details", JSONB),
)
workers = table("worker_heartbeat", field("seen_at", UTC), field("job", optional=True))
