"""
In-process Ollama / chat concurrency gate (Phase 10 Unit 5C).

What this file does:
  1) Limits how many chat turns may hold a heavy Ollama slot at once
  2) Waits for a free slot, capped by the remaining chat work deadline
  3) Always releases the slot in finally (including cancel)

Similar to MCP_MAX_INFLIGHT, but for whole chat-graph turns rather than MCP sessions.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from app import config
from app.observability.deadline import remaining_work_seconds
from app.services.exceptions import OllamaBusyError

_ollama_semaphore: asyncio.Semaphore | None = None
_ollama_semaphore_capacity: int | None = None


def get_ollama_chat_semaphore() -> asyncio.Semaphore:
    global _ollama_semaphore, _ollama_semaphore_capacity
    capacity = max(1, int(config.OLLAMA_MAX_INFLIGHT))
    if _ollama_semaphore is None or _ollama_semaphore_capacity != capacity:
        _ollama_semaphore = asyncio.Semaphore(capacity)
        _ollama_semaphore_capacity = capacity
    return _ollama_semaphore


def reset_ollama_chat_semaphore_for_tests() -> None:
    global _ollama_semaphore, _ollama_semaphore_capacity
    _ollama_semaphore = None
    _ollama_semaphore_capacity = None


def ollama_chat_semaphore_locked_count() -> int:
    """How many chat slots are currently held (for tests)."""
    sem = get_ollama_chat_semaphore()
    capacity = max(1, int(config.OLLAMA_MAX_INFLIGHT))
    return capacity - sem._value  # noqa: SLF001 — test/diagnostic only


@asynccontextmanager
async def ollama_chat_slot() -> AsyncIterator[None]:
    """
    Acquire one Ollama chat slot for the duration of a chat graph turn.

    Wait time counts toward the bound chat deadline (callers should also wrap
    work in asyncio.timeout). If no slot frees before the remaining work budget
    ends, raises OllamaBusyError.
    """
    semaphore = get_ollama_chat_semaphore()
    acquire_timeout = remaining_work_seconds()
    if acquire_timeout is not None and acquire_timeout <= 0.05:
        raise OllamaBusyError("The AI model is busy. Please try again in a moment.")

    try:
        await asyncio.wait_for(semaphore.acquire(), timeout=acquire_timeout)
    except TimeoutError as error:
        raise OllamaBusyError(
            "The AI model is busy. Please try again in a moment."
        ) from error

    try:
        yield
    finally:
        semaphore.release()
