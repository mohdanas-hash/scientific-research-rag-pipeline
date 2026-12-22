"""PostgreSQL + pgvector connection helpers using psycopg v3."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Iterator

from backend.database.models import build_schema_sql
from config import settings

logger = logging.getLogger(__name__)


def _import_psycopg() -> Any:
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError(
            "psycopg is required for PostgreSQL connections. Install with `pip install psycopg[binary] pgvector`."
        ) from exc
    return psycopg


@contextmanager
def get_connection(database_url: str | None = None) -> Iterator[Any]:
    """Yield a psycopg connection and optionally register the pgvector type."""
    psycopg = _import_psycopg()
    url = database_url or settings.database_url
    conn = psycopg.connect(url)
    try:
        try:
            from pgvector.psycopg import register_vector

            register_vector(conn)
        except Exception:
            # pgvector extension may not exist yet before init_schema runs.
            pass
        yield conn
    finally:
        conn.close()


def init_schema(database_url: str | None = None, embedding_dim: int | None = None) -> None:
    """Create the pgvector extension and all tables/indexes idempotently."""
    dim = embedding_dim or settings.embedding_dim
    ddl = build_schema_sql(embedding_dim=dim)
    with get_connection(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(ddl)
        conn.commit()
    logger.info("Initialized PostgreSQL + pgvector schema (embedding_dim=%d).", dim)


def check_connection(database_url: str | None = None) -> bool:
    """Return True if PostgreSQL is reachable."""
    try:
        with get_connection(database_url) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        return True
    except Exception as exc:
        logger.debug("PostgreSQL health check failed: %s", exc)
        return False
