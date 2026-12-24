"""
Per owned-thread checkpoint locks (Phase 8 Unit 4).

Why:
  AsyncSqliteSaver is single-process. Two overlapping turns for the same
  owned thread_id (user_id:conversation_id) must not race ownership peek + ainvoke.

Rules:
  - Different thread_ids stay concurrent
  - Ownership validation runs under the same lock as graph execution
  - Idle lock entries are pruned so the registry cannot grow without bound
"""

# Cell 1: imports
import asyncio
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from app import config

# Cell 2: process-local lock registry (OrderedDict = oldest-idle eviction order)
_registry_guard = asyncio.Lock()
_locks: OrderedDict[str, asyncio.Lock] = OrderedDict()
# thread_ids currently holding their lock (must not be pruned)
_held: set[str] = set()


def _cache_limit() -> int:
    limit = int(config.CHECKPOINT_THREAD_LOCK_CACHE_SIZE)
    return max(16, limit)


async def _get_lock(thread_id: str) -> asyncio.Lock:
    key = (thread_id or "").strip()
    if not key:
        raise ValueError("owned thread_id is required for checkpoint locking.")

    async with _registry_guard:
        existing = _locks.get(key)
        if existing is not None:
            # Move to newest position (still idle until acquired)
            _locks.move_to_end(key)
            return existing

        # Evict idle entries when over capacity
        limit = _cache_limit()
        while len(_locks) >= limit:
            evicted = False
            for candidate in list(_locks.keys()):
                if candidate in _held:
                    continue
                _locks.pop(candidate, None)
                evicted = True
                break
            if not evicted:
                # All entries are held; allow temporary growth rather than deadlock
                break

        lock = asyncio.Lock()
        _locks[key] = lock
        return lock


def reset_thread_locks_for_tests() -> None:
    """Test helper: clear registry between tests."""
    _locks.clear()
    _held.clear()


def thread_lock_registry_size() -> int:
    return len(_locks)


@asynccontextmanager
async def owned_thread_checkpoint_lock(thread_id: str) -> AsyncIterator[None]:
    """Serialize ownership gate + ainvoke + rollback for one owned thread_id."""
    lock = await _get_lock(thread_id)
    await lock.acquire()
    key = thread_id.strip()
    async with _registry_guard:
        _held.add(key)
        _locks.move_to_end(key)
    try:
        yield
    finally:
        lock.release()
        async with _registry_guard:
            _held.discard(key)
            # Opportunistic prune after release when over soft cap
            limit = _cache_limit()
            while len(_locks) > limit:
                removed = False
                for candidate in list(_locks.keys()):
                    if candidate in _held:
                        continue
                    # Prefer removing unlocked idle locks
                    candidate_lock = _locks.get(candidate)
                    if candidate_lock is not None and candidate_lock.locked():
                        continue
                    _locks.pop(candidate, None)
                    removed = True
                    break
                if not removed:
                    break
