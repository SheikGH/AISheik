"""
Lightweight in-process dependency cooldown (deferred Phase 8 Unit 4 item).

Default: OFF. When enabled, repeated hard failures open a short cooldown window
so chat can soft-degrade instead of paying full connect timeouts every request.

Rules:
  - No new packages
  - Config-off by default (DEPENDENCY_COOLDOWN_ENABLED=false)
  - Success clears the failure streak
  - Does not change auth, ownership, or allowlists
"""

# Cell 1: imports
import logging
import threading
import time
from typing import Literal

from app import config

logger = logging.getLogger(__name__)

DependencyName = Literal["ollama", "mcp"]

_lock = threading.Lock()
_state: dict[str, dict[str, float | int]] = {
    "ollama": {"failures": 0, "open_until": 0.0},
    "mcp": {"failures": 0, "open_until": 0.0},
}


def reset_cooldowns_for_tests() -> None:
    with _lock:
        for name in _state:
            _state[name] = {"failures": 0, "open_until": 0.0}


def cooldown_enabled() -> bool:
    return bool(getattr(config, "DEPENDENCY_COOLDOWN_ENABLED", False))


def _threshold() -> int:
    return max(1, int(getattr(config, "DEPENDENCY_COOLDOWN_FAILURE_THRESHOLD", 3)))


def _window_seconds() -> float:
    return max(1.0, float(getattr(config, "DEPENDENCY_COOLDOWN_SECONDS", 30)))


def is_cooled_down(name: DependencyName) -> bool:
    if not cooldown_enabled():
        return False
    with _lock:
        open_until = float(_state[name]["open_until"])
    return time.monotonic() < open_until


def remaining_cooldown_seconds(name: DependencyName) -> float:
    if not cooldown_enabled():
        return 0.0
    with _lock:
        open_until = float(_state[name]["open_until"])
    return max(0.0, open_until - time.monotonic())


def note_dependency_success(name: DependencyName) -> None:
    if not cooldown_enabled():
        return
    with _lock:
        _state[name] = {"failures": 0, "open_until": 0.0}


def note_dependency_failure(name: DependencyName) -> None:
    if not cooldown_enabled():
        return
    with _lock:
        failures = int(_state[name]["failures"]) + 1
        open_until = float(_state[name]["open_until"])
        if failures >= _threshold():
            open_until = time.monotonic() + _window_seconds()
            logger.warning(
                "Dependency cooldown opened | name=%s | failures=%s | seconds=%s",
                name,
                failures,
                _window_seconds(),
            )
            failures = 0
        _state[name] = {"failures": failures, "open_until": open_until}
