"""
Phase 10 Unit 6B — runtime prompt/model version ids.

Offline only: no Ollama, Chroma, or network.
"""

from __future__ import annotations

import json
from pathlib import Path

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
from app.observability.ai_metrics import (
    bind_ai_metrics,
    metrics_log_fields,
    reset_ai_metrics,
    set_metrics_route,
    snapshot_ai_metrics,
)
from app.observability.langsmith_setup import build_run_config


def test_prompt_version_ids_are_stable():
    assert PROMPT_VERSION_GENERAL == "general_v1"
    assert PROMPT_VERSION_RAG == "rag_v1"
    assert PROMPT_VERSION_MCP == "mcp_v1"
    assert PROMPT_VERSION_BY_ROLE == {
        "general": "general_v1",
        "rag": "rag_v1",
        "mcp": "mcp_v1",
    }


def test_prompt_version_for_route_mapping():
    assert prompt_version_for_route("general") == "general_v1"
    assert prompt_version_for_route("rag") == "rag_v1"
    assert prompt_version_for_route("mcp") == "mcp_v1"
    assert prompt_version_for_route("mixed") == "mcp_v1"
    assert prompt_version_for_route("agent") is None
    assert prompt_version_for_route(None) is None


def test_manifest_json_matches_runtime_pointers():
    manifest_path = Path(__file__).resolve().parents[1] / "evals" / "datasets" / "MANIFEST.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["prompt_versions"] == manifest_prompt_pointers()


def test_metrics_bag_seeds_versions_and_sets_primary_on_route():
    token = bind_ai_metrics("corr-6b")
    try:
        snap0 = snapshot_ai_metrics()
        assert snap0 is not None
        assert snap0.get("prompt_version") is None
        assert snap0["prompt_versions"]["general"] == "general_v1"
        assert "chat_model" in snap0["models"]
        assert "router_model" in snap0["models"]
        assert "embedding_model" in snap0["models"]

        set_metrics_route("rag")
        snap = snapshot_ai_metrics()
        assert snap["route"] == "rag"
        assert snap["prompt_version"] == "rag_v1"
        assert "prompt_version=rag_v1" in metrics_log_fields(snap)
    finally:
        reset_ai_metrics(token)


def test_langsmith_run_config_includes_governance_ids():
    cfg = build_run_config("conv-6b", route="general")
    meta = cfg["metadata"]
    assert meta["prompt_version"] == "general_v1"
    assert meta["prompt_versions"]["mcp"] == "mcp_v1"
    assert meta["chat_model"] == configured_model_metadata()["chat_model"]
    assert "SHOPPING_ASSISTANT" not in json.dumps(meta)


def test_governance_trace_metadata_never_includes_prompt_body():
    meta = governance_trace_metadata(prompt_role="general")
    blob = json.dumps(meta)
    assert "general_v1" in blob
    assert "You are a helpful" not in blob
    assert "faq_context" not in blob
