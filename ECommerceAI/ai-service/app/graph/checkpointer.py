"""
LangGraph checkpointer factory and process lifecycle (Hardening Phase 4 + multi-instance Step A).

Backends:
  - memory   → InMemorySaver (tests / explicit rollback)
  - sqlite   → AsyncSqliteSaver (durable single-instance local learning)
  - postgres → AsyncPostgresSaver via AsyncConnectionPool (opt-in multi-instance)

SQLite/Postgres are opened once per FastAPI lifespan and closed on shutdown.
Never silently falls back to memory when sqlite/postgres was configured.
"""

from __future__ import annotations

import logging
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from app import config

logger = logging.getLogger(__name__)

_CHECKPOINTER: Any | None = None
_SQLITE_CONN: Any | None = None
_POSTGRES_POOL: Any | None = None
_ACTIVE_BACKEND: str | None = None


class CheckpointerInitError(RuntimeError):
    """Raised when the configured checkpointer cannot be initialized."""


def get_active_backend() -> str | None:
    return _ACTIVE_BACKEND


def get_checkpointer() -> Any:
    # Step 1: prefer the lifespan-initialized saver
    if _CHECKPOINTER is not None:
        return _CHECKPOINTER

    # Step 2: lazy memory only — never invent a durable connection outside lifespan
    if config.LANGGRAPH_CHECKPOINT_BACKEND == "memory":
        reset_checkpointer()
        return _CHECKPOINTER

    raise CheckpointerInitError(
        "Checkpointer is not initialized. "
        "Start the app lifespan or set LANGGRAPH_CHECKPOINT_BACKEND=memory."
    )


def _durable_connection_open() -> bool:
    return _SQLITE_CONN is not None or _POSTGRES_POOL is not None


def reset_checkpointer() -> None:
    """Replace the in-process saver with a fresh InMemorySaver (test isolation)."""
    global _CHECKPOINTER, _SQLITE_CONN, _POSTGRES_POOL, _ACTIVE_BACKEND
    if _durable_connection_open():
        raise CheckpointerInitError(
            "Cannot reset_checkpointer while a durable checkpointer connection is open. "
            "Shut down the checkpointer first or use memory mode in tests."
        )
    _CHECKPOINTER = InMemorySaver()
    _ACTIVE_BACKEND = "memory"


def set_checkpointer_for_tests(saver: Any, *, backend: str = "memory") -> None:
    """Allow unit tests to inject an isolated saver without touching lifespan."""
    global _CHECKPOINTER, _ACTIVE_BACKEND
    if _durable_connection_open():
        raise CheckpointerInitError("Cannot replace checkpointer while a durable backend is active.")
    _CHECKPOINTER = saver
    _ACTIVE_BACKEND = backend


async def _init_sqlite() -> Any:
    global _CHECKPOINTER, _SQLITE_CONN, _ACTIVE_BACKEND

    db_path = config.LANGGRAPH_CHECKPOINT_SQLITE_PATH
    if db_path is None:
        raise CheckpointerInitError(
            "LANGGRAPH_CHECKPOINT_SQLITE_PATH is required when backend=sqlite."
        )

    try:
        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    except ImportError as error:
        raise CheckpointerInitError(
            "langgraph-checkpoint-sqlite is not installed. "
            "Install langgraph-checkpoint-sqlite or set LANGGRAPH_CHECKPOINT_BACKEND=memory."
        ) from error

    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = await aiosqlite.connect(str(db_path))
        saver = AsyncSqliteSaver(conn)
        await saver.setup()
    except Exception as error:
        raise CheckpointerInitError(
            f"Failed to initialize SQLite checkpointer at {db_path}."
        ) from error

    _SQLITE_CONN = conn
    _CHECKPOINTER = saver
    _ACTIVE_BACKEND = "sqlite"
    logger.info(
        "LangGraph checkpointer ready | backend=sqlite | path=%s | strict_msgpack=%s",
        db_path,
        config.LANGGRAPH_STRICT_MSGPACK,
    )
    return _CHECKPOINTER


async def _init_postgres() -> Any:
    global _CHECKPOINTER, _POSTGRES_POOL, _ACTIVE_BACKEND

    uri = (config.LANGGRAPH_CHECKPOINT_POSTGRES_URI or "").strip()
    if not uri:
        raise CheckpointerInitError(
            "LANGGRAPH_CHECKPOINT_POSTGRES_URI is required when backend=postgres."
        )

    try:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        from psycopg.rows import dict_row
        from psycopg_pool import AsyncConnectionPool
    except ImportError as error:
        raise CheckpointerInitError(
            "langgraph-checkpoint-postgres (and psycopg[binary]/psycopg-pool) is not installed. "
            "Install dependencies or set LANGGRAPH_CHECKPOINT_BACKEND=sqlite|memory."
        ) from error

    pool_size = max(1, int(config.LANGGRAPH_CHECKPOINT_POSTGRES_POOL_SIZE))
    try:
        pool = AsyncConnectionPool(
            conninfo=uri,
            max_size=pool_size,
            open=False,
            kwargs={
                "autocommit": True,
                "prepare_threshold": None,
                "row_factory": dict_row,
            },
        )
        await pool.open()
        saver = AsyncPostgresSaver(pool)
        await saver.setup()
    except CheckpointerInitError:
        raise
    except Exception as error:
        # Best-effort close if open() succeeded but setup failed
        try:
            if "pool" in locals():
                await pool.close()
        except Exception:
            logger.exception("Error closing Postgres pool after failed checkpointer init")
        raise CheckpointerInitError(
            "Failed to initialize Postgres checkpointer. "
            "Check LANGGRAPH_CHECKPOINT_POSTGRES_URI and that the database is reachable."
        ) from error

    _POSTGRES_POOL = pool
    _CHECKPOINTER = saver
    _ACTIVE_BACKEND = "postgres"
    # Never log the URI (may contain password)
    logger.info(
        "LangGraph checkpointer ready | backend=postgres | pool_size=%s | strict_msgpack=%s",
        pool_size,
        config.LANGGRAPH_STRICT_MSGPACK,
    )
    return _CHECKPOINTER


async def init_checkpointer() -> Any:
    """Open the configured checkpointer for this process. Called from FastAPI lifespan."""
    global _CHECKPOINTER, _ACTIVE_BACKEND

    if _CHECKPOINTER is not None and _ACTIVE_BACKEND == config.LANGGRAPH_CHECKPOINT_BACKEND:
        return _CHECKPOINTER

    await shutdown_checkpointer()

    backend = (config.LANGGRAPH_CHECKPOINT_BACKEND or "memory").strip().lower()
    if backend == "memory":
        _CHECKPOINTER = InMemorySaver()
        _ACTIVE_BACKEND = "memory"
        logger.info("LangGraph checkpointer ready | backend=memory")
        return _CHECKPOINTER

    if backend == "sqlite":
        return await _init_sqlite()

    if backend == "postgres":
        return await _init_postgres()

    raise CheckpointerInitError(
        f"Unsupported LANGGRAPH_CHECKPOINT_BACKEND={backend!r}. "
        "Use 'memory', 'sqlite', or 'postgres'."
    )


async def shutdown_checkpointer() -> None:
    """Close SQLite/Postgres (if any) and clear the process registry."""
    global _CHECKPOINTER, _SQLITE_CONN, _POSTGRES_POOL, _ACTIVE_BACKEND

    conn = _SQLITE_CONN
    pool = _POSTGRES_POOL
    _SQLITE_CONN = None
    _POSTGRES_POOL = None
    _CHECKPOINTER = None
    _ACTIVE_BACKEND = None

    if conn is not None:
        try:
            await conn.close()
            logger.info("LangGraph SQLite checkpointer connection closed")
        except Exception:
            logger.exception("Error closing LangGraph SQLite checkpointer connection")

    if pool is not None:
        try:
            await pool.close()
            logger.info("LangGraph Postgres checkpointer pool closed")
        except Exception:
            logger.exception("Error closing LangGraph Postgres checkpointer pool")
