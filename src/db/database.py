"""Database engine and session factory supporting both SQLite (local) and PostgreSQL (Docker/prod)."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    """Base SQLAlchemy declarative class for all DocVerify-Edge tables."""


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine with SQLite parent-dir creation and thread-safe args."""
    connect_args: dict[str, object] = {}
    if database_url.startswith("sqlite:///"):
        db_file = Path(database_url.removeprefix("sqlite:///"))
        if str(db_file) != ":memory:":
            db_file.parent.mkdir(parents=True, exist_ok=True)
        connect_args = {"check_same_thread": False}
    return create_engine(database_url, connect_args=connect_args, pool_pre_ping=True)


def get_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Create all tables if they do not exist."""
    from src.db import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
