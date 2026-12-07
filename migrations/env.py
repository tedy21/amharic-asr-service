"""Alembic environment. The database URL comes from DATABASE_URL, like the app.

uv run alembic upgrade head                                # apply migrations
uv run alembic revision --autogenerate -m "add x column"   # after changing app/models.py
"""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context

from app.config import Settings
from app.models import Base, make_engine

config = context.config
if config.config_file_name is not None and config.attributes.get("configure_logging", True):
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def database_url() -> str:
    # Tests pass the URL in directly; otherwise use the app's settings.
    if url := config.get_main_option("sqlalchemy.url"):
        return url
    settings = Settings.from_env()
    settings.check()
    return settings.database_url


def run_migrations_offline() -> None:
    context.configure(url=database_url(), target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = make_engine(database_url())
    with engine.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=connection.dialect.name == "sqlite",  # SQLite cannot ALTER much
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
