from alembic import context

from backend.app.config import engine
from backend.app.schema_v1 import metadata

with engine.begin() as connection:
    context.configure(connection=connection, target_metadata=metadata)
    with context.begin_transaction():
        context.run_migrations()
