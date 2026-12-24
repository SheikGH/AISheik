"""
Multi-instance Step A — offline Postgres checkpointer factory tests.

No live Postgres required. Covers fail-closed config and import-path wiring.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from app.graph.checkpointer import (
    CheckpointerInitError,
    get_active_backend,
    init_checkpointer,
    reset_checkpointer,
    shutdown_checkpointer,
)


@pytest.fixture(autouse=True)
async def _isolate_checkpointer():
    await shutdown_checkpointer()
    reset_checkpointer()
    yield
    await shutdown_checkpointer()
    reset_checkpointer()


@pytest.mark.asyncio
async def test_postgres_requires_uri(monkeypatch):
    monkeypatch.setattr("app.config.LANGGRAPH_CHECKPOINT_BACKEND", "postgres")
    monkeypatch.setattr("app.config.LANGGRAPH_CHECKPOINT_POSTGRES_URI", "")

    with pytest.raises(CheckpointerInitError, match="POSTGRES_URI"):
        await init_checkpointer()

    assert get_active_backend() is None


@pytest.mark.asyncio
async def test_unsupported_backend_lists_postgres(monkeypatch):
    monkeypatch.setattr("app.config.LANGGRAPH_CHECKPOINT_BACKEND", "redis")

    with pytest.raises(CheckpointerInitError, match="postgres"):
        await init_checkpointer()


@pytest.mark.asyncio
async def test_postgres_init_uses_pool_and_setup(monkeypatch):
    monkeypatch.setattr("app.config.LANGGRAPH_CHECKPOINT_BACKEND", "postgres")
    monkeypatch.setattr(
        "app.config.LANGGRAPH_CHECKPOINT_POSTGRES_URI",
        "postgresql://ecommerce:ecommerce@127.0.0.1:5432/ecommerce_checkpoints",
    )
    monkeypatch.setattr("app.config.LANGGRAPH_CHECKPOINT_POSTGRES_POOL_SIZE", 4)

    fake_pool = MagicMock()
    fake_pool.open = AsyncMock()
    fake_pool.close = AsyncMock()

    fake_saver = MagicMock()
    fake_saver.setup = AsyncMock()

    class FakePoolCls:
        def __init__(self, *args, **kwargs):
            self.kwargs = kwargs
            assert kwargs["max_size"] == 4
            assert kwargs["kwargs"]["autocommit"] is True
            assert kwargs["kwargs"]["prepare_threshold"] is None

        async def open(self):
            await fake_pool.open()

        async def close(self):
            await fake_pool.close()

    def fake_saver_ctor(pool):
        assert pool is not None
        return fake_saver

    monkeypatch.setattr(
        "psycopg_pool.AsyncConnectionPool",
        FakePoolCls,
        raising=False,
    )
    # Patch where the factory imports from inside _init_postgres
    import sys
    from types import ModuleType

    fake_aio = ModuleType("langgraph.checkpoint.postgres.aio")
    fake_aio.AsyncPostgresSaver = fake_saver_ctor  # type: ignore[attr-defined]
    fake_postgres = ModuleType("langgraph.checkpoint.postgres")
    fake_postgres.aio = fake_aio  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langgraph.checkpoint.postgres", fake_postgres)
    monkeypatch.setitem(sys.modules, "langgraph.checkpoint.postgres.aio", fake_aio)

    fake_rows = ModuleType("psycopg.rows")
    fake_rows.dict_row = object()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "psycopg.rows", fake_rows)

    fake_pool_mod = ModuleType("psycopg_pool")
    fake_pool_mod.AsyncConnectionPool = FakePoolCls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "psycopg_pool", fake_pool_mod)

    saver = await init_checkpointer()
    assert saver is fake_saver
    assert get_active_backend() == "postgres"
    fake_saver.setup.assert_awaited_once()
    fake_pool.open.assert_awaited_once()

    await shutdown_checkpointer()
    assert get_active_backend() is None
