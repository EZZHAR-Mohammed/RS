"""Contrat initial immuable. Les évolutions doivent ajouter une révision."""

from alembic import op

from backend.app.schema_v1 import metadata

revision = "0001"
down_revision = None


def upgrade():
    for table in metadata.sorted_tables:
        table.create(op.get_bind())


def downgrade():
    for table in reversed(metadata.sorted_tables):
        table.drop(op.get_bind())
