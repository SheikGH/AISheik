"""
HTTP disconnect watching for long-running chat turns (Phase 8 Unit 4).

Starlette/FastAPI expose Request.is_disconnected() for ASGI disconnect detection.
BFF CancellationToken aborting the outbound HTTP call does not automatically cancel
Python work — this watcher polls disconnect and cancels the chat task explicitly.
"""

# Cell 1: imports
import asyncio
from collections.abc import Awaitable
from typing import TypeVar

from fastapi import Request

from app.services.exceptions import ClientDisconnectedError, remember_chat_route

T = TypeVar("T")


def _remember_carried_route(error: BaseException) -> None:
    """Copy a route stamped inside the chat task into this request's context."""
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        carried = getattr(current, "ai_route", None)
        if carried:
            remember_chat_route(str(carried))
            return
        current = current.__cause__ or current.__context__


def _task_result(task: asyncio.Future[T]) -> T:
    try:
        return task.result()
    except BaseException as error:
        _remember_carried_route(error)
        raise


# Cell 2: await a coroutine, cancel it if the client disconnects
async def await_unless_disconnected(
    request: Request,
    coro: Awaitable[T],
    *,
    poll_seconds: float = 0.25,
) -> T:
    task = asyncio.ensure_future(coro)
    try:
        while not task.done():
            if await request.is_disconnected():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    raise ClientDisconnectedError(
                        "Client disconnected during chat."
                    ) from None
                # Task finished between disconnect check and cancel
                return _task_result(task)

            done, _pending = await asyncio.wait({task}, timeout=max(0.05, poll_seconds))
            if done:
                break

        return _task_result(task)
    except ClientDisconnectedError:
        raise
    except asyncio.CancelledError:
        if not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        raise
