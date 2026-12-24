"""
Runtime prompt + model version ids (Phase 10 Unit 6B).

What this file does:
  1) Defines stable prompt_version ids (general_v1 / rag_v1 / mcp_v1)
  2) Maps chat routes to those ids
  3) Builds privacy-safe metadata for LangSmith and the metrics bag

Ids only — never the prompt text. Bump the id when the system prompt meaning changes.
"""

from __future__ import annotations

from app import config

# Cell 1: runtime ids (bump when the corresponding system prompt changes)
PROMPT_VERSION_GENERAL = "general_v1"
PROMPT_VERSION_RAG = "rag_v1"
PROMPT_VERSION_MCP = "mcp_v1"

PROMPT_VERSION_BY_ROLE: dict[str, str] = {
    "general": PROMPT_VERSION_GENERAL,
    "rag": PROMPT_VERSION_RAG,
    "mcp": PROMPT_VERSION_MCP,
}

# Cell 2: eval MANIFEST pointers (must stay in sync with evals/datasets/MANIFEST.json)
_MANIFEST_POINTERS: dict[str, str] = {
    "general": (
        f"{PROMPT_VERSION_GENERAL}@SHOPPING_ASSISTANT_SYSTEM_PROMPT"
        "@app/services/langchain_service.py"
    ),
    "rag": (
        f"{PROMPT_VERSION_RAG}@GROUNDED_ANSWER_SYSTEM_PROMPT"
        "@app/services/rag_chain.py"
    ),
    "mcp": (
        f"{PROMPT_VERSION_MCP}@MCP_SHOPPING_ASSISTANT_SYSTEM_PROMPT"
        "@app/services/mcp_chat_service.py"
    ),
}


def manifest_prompt_pointers() -> dict[str, str]:
    """Eval baseline pointers: version@CONSTANT@path."""
    return dict(_MANIFEST_POINTERS)


def prompt_version_for_route(route: str | None) -> str | None:
    """
    Primary prompt_version for a chat route.

    mixed uses the MCP catalog prompt as the primary tool-loop identity.
    agent / unknown routes leave prompt_version unset (no invented id).
    """
    cleaned = (route or "").strip().lower()
    if cleaned in {"general", "rag", "mcp"}:
        return PROMPT_VERSION_BY_ROLE[cleaned]
    if cleaned == "mixed":
        return PROMPT_VERSION_MCP
    return None


def configured_model_metadata() -> dict[str, str]:
    """Configured model names by role (not a live ollama list)."""
    return {
        "chat_model": str(config.OLLAMA_MODEL),
        "router_model": str(config.LANGGRAPH_ROUTER_MODEL),
        "embedding_model": str(config.EMBEDDING_MODEL),
    }


def governance_trace_metadata(
    *,
    route: str | None = None,
    prompt_role: str | None = None,
) -> dict[str, object]:
    """
    Privacy-safe ids for LangSmith metadata / child runs.

    Includes the full prompt catalog plus optional primary prompt_version.
    """
    meta: dict[str, object] = {
        "prompt_versions": dict(PROMPT_VERSION_BY_ROLE),
        **configured_model_metadata(),
    }
    role = (prompt_role or "").strip().lower() or None
    if role and role in PROMPT_VERSION_BY_ROLE:
        meta["prompt_version"] = PROMPT_VERSION_BY_ROLE[role]
    else:
        primary = prompt_version_for_route(route)
        if primary:
            meta["prompt_version"] = primary
    return meta
