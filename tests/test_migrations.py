"""The Alembic migrations must build exactly the tables in app/models.py."""

import os
from pathlib import Path

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.migration import MigrationContext
from sqlalchemy import inspect

from app.models import Base, make_engine
from tests.conftest import reset_test_database

ROOT = Path(__file__).resolve().parents[1]


def alembic_config(url: str) -> Config:
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", url)
    cfg.attributes["configure_logging"] = False
    return cfg


def fresh_url(tmp_path) -> str:
    """SQLite, or the PostgreSQL test database (emptied) when TEST_DATABASE_URL is set."""
    url = os.environ.get("TEST_DATABASE_URL")
    if url:
        reset_test_database(url)
        return url
    return f"sqlite:///{tmp_path}/migrated.db"


def test_migrations_match_models(tmp_path):
    url = fresh_url(tmp_path)
    command.upgrade(alembic_config(url), "head")
    with make_engine(url).connect() as conn:
        diff = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    assert diff == [], "models changed: run `alembic revision --autogenerate`"


def test_downgrade_removes_everything(tmp_path):
    url = fresh_url(tmp_path)
    cfg = alembic_config(url)
    command.upgrade(cfg, "head")
    command.downgrade(cfg, "base")
    assert inspect(make_engine(url)).get_table_names() == ["alembic_version"]
