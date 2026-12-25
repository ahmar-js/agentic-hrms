"""Database engine and sessions. All database access goes through here."""
from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from policy_pipeline.config import settings

engine = create_engine(
    settings.database_url(), pool_pre_ping=True, connect_args={"connect_timeout": 10}
)
SessionLocal = sessionmaker(engine, expire_on_commit=False)


@contextmanager
def get_session() -> Iterator[Session]:
    """Commit if the block succeeds, roll back if it raises."""
    with SessionLocal.begin() as session:
        yield session
