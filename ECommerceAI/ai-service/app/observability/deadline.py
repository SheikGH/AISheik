"""
Per-request chat deadline helpers (Phase 8 Unit 4).

What this file does:
  1) Stores an absolute monotonic deadline in a ContextVar for one chat request
  2) Reports remaining seconds so inner waits (MCP, tools) can clamp timeouts
  3) Reserves cleanup time so cancel/timeout can still roll back checkpoints

Rules:
  - Bind at the start of each chat request and reset in finally
  - Do not invent retries; deadline only bounds work
"""

# Cell 1: imports
import time
from contextvars import ContextVar, Token

from app import config

# Cell 2: absolute deadline (time.monotonic()) for the current chat request
_deadline_at: ContextVar[float | None] = ContextVar("chat_deadline_at", default=None)


# Cell 3: bind / reset
def bind_chat_deadline(total_seconds: float | None = None) -> Token:
    # Step 1: resolve total wall budget (includes cleanup reserve conceptually)
    total = float(config.CHAT_DEADLINE_SECONDS if total_seconds is None else total_seconds)
    if total <= 0:
        total = float(config.CHAT_DEADLINE_SECONDS)
    return _deadline_at.set(time.monotonic() + total)


def reset_chat_deadline(token: Token) -> None:
    _deadline_at.reset(token)


def get_deadline_at() -> float | None:
    return _deadline_at.get()


# Cell 4: remaining time helpers
def remaining_deadline_seconds() -> float | None:
    deadline = _deadline_at.get()
    if deadline is None:
        return None
    return max(0.0, deadline - time.monotonic())


def cleanup_reserve_seconds() -> float:
    reserve = float(config.CHAT_CLEANUP_RESERVE_SECONDS)
    return max(0.0, reserve)


def remaining_work_seconds() -> float | None:
    """
    Seconds left for graph/MCP work after reserving cleanup/rollback time.

    When no deadline is bound, returns None (callers use their own timeouts).
    """
    remaining = remaining_deadline_seconds()
    if remaining is None:
        return None
    return max(0.0, remaining - cleanup_reserve_seconds())


def clamp_timeout(configured_seconds: float) -> float:
    """
    Cap a configured inner timeout by the remaining work budget.

    Always returns a positive float so asyncio.wait_for never gets 0/None unexpectedly.
    """
    configured = max(0.05, float(configured_seconds))
    work = remaining_work_seconds()
    if work is None:
        return configured
    if work <= 0.05:
        return 0.05
    return min(configured, work)
