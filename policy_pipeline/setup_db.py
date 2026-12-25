"""Create the database, the pgvector extension, the tables and the organisation.

Safe to run again: it only adds what is missing and never deletes anything.
Run from the project root:  python -m policy_pipeline.setup_db
"""
import sys

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import OperationalError

from policy_pipeline.config import settings
from policy_pipeline.db import engine, get_session
from policy_pipeline.models import Base, Organization

PGVECTOR_MISSING = """pgvector is not installed on this PostgreSQL server (version {version}).
Nothing was created. Install pgvector for this version, then run this again:
https://github.com/pgvector/pgvector#windows"""


def create_database() -> None:
    """Uses the built-in 'postgres' database, since ours may not exist yet."""
    server = create_engine(settings.database_url("postgres"), isolation_level="AUTOCOMMIT")
    try:
        with server.connect() as conn:
            if not conn.scalar(
                text("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'")
            ):
                sys.exit(PGVECTOR_MISSING.format(version=conn.scalar(text("SHOW server_version"))))

            name = settings.postgres_db
            if conn.scalar(text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": name}):
                print(f"Database '{name}' already exists")
            else:
                quoted = conn.dialect.identifier_preparer.quote_identifier(name)
                conn.execute(text(f"CREATE DATABASE {quoted} ENCODING 'UTF8' TEMPLATE template0"))
                print(f"Database '{name}' created")
    finally:
        server.dispose()


def create_tables() -> None:
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        existing = set(inspect(conn).get_table_names())
        Base.metadata.create_all(conn)
        # Added after the first setup, so an older database does not have them.
        conn.execute(text("ALTER TABLE clauses ADD COLUMN IF NOT EXISTS links TEXT[] NOT NULL DEFAULT '{}'"))
        conn.execute(text("ALTER TABLE chunks ADD COLUMN IF NOT EXISTS clause_positions INTEGER[] NOT NULL"))
    for table in Base.metadata.sorted_tables:
        print(f"  {table.name}: {'already exists' if table.name in existing else 'created'}")


def create_organization() -> None:
    with get_session() as session:
        session.execute(
            insert(Organization)
            .values(slug=settings.org_slug, name=settings.org_name)
            .on_conflict_do_nothing(index_elements=["slug"])
        )
    print(f"Organisation '{settings.org_name}' ready")


def main() -> None:
    try:
        create_database()
        create_tables()
        create_organization()
    except OperationalError as error:
        sys.exit(f"Could not connect to PostgreSQL. Check .env and that it is running.\n{error.orig}")
    print("Setup complete")


if __name__ == "__main__":
    main()
