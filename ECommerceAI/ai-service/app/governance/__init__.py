"""
AI governance helpers (Phase 10 Unit 6).

Prompt/model version ids for traces and metrics — not a governance platform.
"""

from app.governance.prompt_versions import (
    PROMPT_VERSION_BY_ROLE,
    PROMPT_VERSION_GENERAL,
    PROMPT_VERSION_MCP,
    PROMPT_VERSION_RAG,
    configured_model_metadata,
    governance_trace_metadata,
    manifest_prompt_pointers,
    prompt_version_for_route,
)

__all__ = [
    "PROMPT_VERSION_BY_ROLE",
    "PROMPT_VERSION_GENERAL",
    "PROMPT_VERSION_MCP",
    "PROMPT_VERSION_RAG",
    "configured_model_metadata",
    "governance_trace_metadata",
    "manifest_prompt_pointers",
    "prompt_version_for_route",
]
