"""
Staging and Production secret checks.

Development leaves AI_ENVIRONMENT unset, and this module then does nothing.
The plaintext Development secrets stay in the existing Development files.
This module compares SHA-256 digests of those retired values.
"""

import hashlib
import os

_RETIRED_BROWSER_JWT_SHA256 = "7fa66aec1ffdde6ac6bc357d6dd32848ade71968b578811996b46402ad24f8b1"
_RETIRED_INTERNAL_JWT_SHA256 = "75bd8bf589339df279b78755bf16735d44dfeef663f267577feda9b6c3714827"
_RETIRED_LANGSMITH_SAMPLE_SHA256 = "beb5ae09e3567bf50a9b0c02113f413f3f86fd082edd9af2b13cd62ca95c1b5e"

_PLACEHOLDER_MARKERS = (
    "change_me",
    "changeme",
    "placeholder",
    "replace_me",
    "your-secret",
    "dev-signing-key",
    "dev-internal-ai-key",
)

_LOCKED_OFF_FLAGS = (
    "AGENT_TOOL_EXECUTION_ENABLED",
    "AGENT_HITL_ENABLED",
    "AGENT_LIVE_WRITES_ENABLED",
)


def is_deployed_environment(environment: str | None = None) -> bool:
    name = _environment_name() if environment is None else environment.strip().lower()
    return name in {"staging", "production"}


def ensure_deployment_secrets() -> None:
    environment = _environment_name()
    if environment not in {"staging", "production"}:
        return

    key = os.getenv("INTERNAL_AI_JWT_KEY", "").strip()
    key_hash = _sha256(key)
    if len(key) < 32 or _is_placeholder(key) or key_hash in {
        _RETIRED_BROWSER_JWT_SHA256,
        _RETIRED_INTERNAL_JWT_SHA256,
    }:
        raise RuntimeError(
            "INTERNAL_AI_JWT_KEY is missing, too short, a placeholder, or a Development secret."
        )

    tracing_on = os.getenv("LANGSMITH_TRACING", "false").strip().lower() in {"1", "true", "yes"}
    langsmith_key = os.getenv("LANGSMITH_API_KEY", "").strip()
    langsmith_hash = _sha256(langsmith_key) if langsmith_key else ""
    retired_langsmith = langsmith_hash == _RETIRED_LANGSMITH_SAMPLE_SHA256
    if environment == "production":
        if tracing_on or langsmith_key:
            raise RuntimeError("LangSmith stays off in production.")
    elif tracing_on and (
        len(langsmith_key) < 8 or _is_placeholder(langsmith_key) or retired_langsmith
    ):
        raise RuntimeError("Staging LangSmith tracing requires a key that is not a Development sample.")
    elif langsmith_key and (_is_placeholder(langsmith_key) or retired_langsmith):
        raise RuntimeError("LANGSMITH_API_KEY must not be a placeholder or the Development sample.")

    for name in _LOCKED_OFF_FLAGS:
        if os.getenv(name, "false").strip().lower() in {"1", "true", "yes"}:
            raise RuntimeError(f"{name} must stay false in staging and production.")


def _environment_name() -> str:
    return os.getenv("AI_ENVIRONMENT", "").strip().lower()


def _is_placeholder(value: str) -> bool:
    lowered = value.lower()
    return any(marker in lowered for marker in _PLACEHOLDER_MARKERS)


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
