"""
Phase 8 Unit 3 + Phase 10 Unit 4B — offline AI metrics ContextVar tests.

No Ollama. Covers bind/reset isolation, actual token capture, missing usage,
stage timers, MCP tool timing once, RAG/MCP/agent counters, and privacy-safe snapshots.
"""

import time
from types import SimpleNamespace

from app.observability.ai_metrics import (
    bind_ai_metrics,
    get_ai_metrics,
    metrics_log_fields,
    record_agent_metrics,
    record_embedding_call,
    record_mcp_tool_durations,
    record_model_call_without_usage,
    record_rag_citation_status,
    record_rag_rerank,
    record_rag_retrieval,
    record_usage_from_message,
    reset_ai_metrics,
    set_metrics_route,
    snapshot_ai_metrics,
    stage_timer,
)


def test_bind_reset_isolates_requests():
    token_a = bind_ai_metrics("corr-a")
    set_metrics_route("rag")
    assert get_ai_metrics()["route"] == "rag"
    reset_ai_metrics(token_a)

    assert get_ai_metrics() is None

    token_b = bind_ai_metrics("corr-b")
    assert get_ai_metrics()["route"] is None
    assert get_ai_metrics()["correlation_id"] == "corr-b"
    reset_ai_metrics(token_b)


def test_record_usage_from_message_sums_actual_tokens_only():
    token = bind_ai_metrics("corr-tokens")
    try:
        msg1 = SimpleNamespace(
            id="m1",
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        )
        msg2 = SimpleNamespace(
            id="m2",
            usage_metadata={"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
        )
        record_usage_from_message(msg1, role="chat", model_name="llama3.2:3b", duration_ms=12.5)
        record_usage_from_message(msg2, role="chat", model_name="llama3.2:3b")
        # Duplicate of msg1 must not double-count tokens
        record_usage_from_message(msg1, role="chat", model_name="llama3.2:3b")

        snap = snapshot_ai_metrics()
        assert snap["tokens"]["prompt"] == 13
        assert snap["tokens"]["completion"] == 7
        assert snap["tokens"]["total"] == 20
        assert snap["tokens"]["source"] == "ollama"
        assert snap["tokens_complete"] is True
        assert snap["model_calls"] == 3
        assert snap["calls"][0] == {
            "role": "chat",
            "model": "llama3.2:3b",
            "duration_ms": 12.5,
        }
    finally:
        reset_ai_metrics(token)


def test_chat_call_records_role_and_configured_model():
    token = bind_ai_metrics("corr-chat-role")
    try:
        record_usage_from_message(
            SimpleNamespace(
                id="chat-1",
                usage_metadata={"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
            ),
            role="chat",
            model_name="llama3.2:3b",
            duration_ms=50.0,
        )
        snap = snapshot_ai_metrics()
        assert snap["calls"] == [
            {"role": "chat", "model": "llama3.2:3b", "duration_ms": 50.0}
        ]
        assert snap["tokens"]["prompt"] == 2
        assert snap["tokens_complete"] is True
    finally:
        reset_ai_metrics(token)


def test_router_call_records_model_without_inventing_tokens():
    token = bind_ai_metrics("corr-router-role")
    try:
        record_model_call_without_usage(
            role="router",
            model_name="qwen2.5:7b",
            duration_ms=33.0,
        )
        snap = snapshot_ai_metrics()
        assert snap["calls"] == [
            {"role": "router", "model": "qwen2.5:7b", "duration_ms": 33.0}
        ]
        assert snap["tokens"]["prompt"] is None
        assert snap["tokens"]["completion"] is None
        assert snap["tokens"]["total"] is None
        assert snap["tokens_complete"] is False
        assert 42 not in (snap["tokens"].values())
    finally:
        reset_ai_metrics(token)


def test_embedding_call_records_model_and_leaves_tokens_alone():
    token = bind_ai_metrics("corr-embed-role")
    try:
        record_embedding_call(model_name="nomic-embed-text", duration_ms=18.0)
        snap = snapshot_ai_metrics()
        assert snap["calls"] == [
            {"role": "embedding", "model": "nomic-embed-text", "duration_ms": 18.0}
        ]
        assert snap["tokens"]["prompt"] is None
        assert snap["tokens"]["completion"] is None
        assert snap["tokens"]["total"] is None
        # Embedding alone does not invent counts; incomplete only because no usage was recorded
        assert snap["tokens_complete"] is False
        assert snap["model_calls"] == 1
    finally:
        reset_ai_metrics(token)


def test_tokens_complete_false_when_any_counted_call_lacked_metadata():
    token = bind_ai_metrics("corr-mixed-complete")
    try:
        record_usage_from_message(
            SimpleNamespace(
                id="ok",
                usage_metadata={"input_tokens": 4, "output_tokens": 1, "total_tokens": 5},
            ),
            role="chat",
            model_name="llama3.2:3b",
        )
        record_model_call_without_usage(role="router", model_name="qwen2.5:7b")
        snap = snapshot_ai_metrics()
        assert snap["tokens"]["prompt"] == 4
        assert snap["tokens_complete"] is False
        assert [item["role"] for item in snap["calls"]] == ["chat", "router"]
    finally:
        reset_ai_metrics(token)


def test_missing_usage_metadata_stays_null_and_incomplete():
    token = bind_ai_metrics("corr-missing")
    try:
        record_usage_from_message(SimpleNamespace(id="no-usage", usage_metadata=None))
        snap = snapshot_ai_metrics()
        assert snap["tokens"]["prompt"] is None
        assert snap["tokens"]["completion"] is None
        assert snap["tokens"]["total"] is None
        assert snap["tokens"]["source"] is None
        assert snap["tokens_complete"] is False
        assert snap["model_calls"] == 1
    finally:
        reset_ai_metrics(token)


def test_stage_timer_records_milliseconds():
    token = bind_ai_metrics("corr-stages")
    try:
        with stage_timer("rag_retrieve"):
            time.sleep(0.01)
        snap = snapshot_ai_metrics()
        assert "rag_retrieve" in snap["stages_ms"]
        assert snap["stages_ms"]["rag_retrieve"] >= 5.0
    finally:
        reset_ai_metrics(token)


def test_nested_rag_stages_must_not_be_summed():
    """rag_retrieve already includes rewrite/embed/rerank — do not add them together."""
    from app.observability.ai_metrics import add_stage_ms

    token = bind_ai_metrics("corr-nested")
    try:
        add_stage_ms("rag_retrieve", 100.0)
        add_stage_ms("rag_rewrite", 20.0)
        add_stage_ms("rag_embed", 30.0)
        add_stage_ms("rag_rerank", 40.0)
        snap = snapshot_ai_metrics()
        stages = snap["stages_ms"]
        nested_sum = (
            stages["rag_rewrite"]
            + stages["rag_embed"]
            + stages["rag_rerank"]
            + stages["rag_retrieve"]
        )
        # Document the pitfall: nested_sum over-counts; callers must not treat it as turn RAG time
        assert nested_sum == 190.0
        assert stages["rag_retrieve"] == 100.0
        assert nested_sum > stages["rag_retrieve"]
    finally:
        reset_ai_metrics(token)


def test_mcp_tool_durations_recorded_once():
    token = bind_ai_metrics("corr-mcp")
    try:
        results = [
            {"tool": "search_products", "ok": True, "duration_ms": 12.5, "outcome": "success"},
            {"tool": "get_categories", "ok": True, "duration_ms": 7.5, "outcome": "success"},
        ]
        record_mcp_tool_durations(results)
        record_mcp_tool_durations(results)  # second call must no-op

        snap = snapshot_ai_metrics()
        assert snap["stages_ms"]["mcp_tool:search_products"] == 12.5
        assert snap["stages_ms"]["mcp_tool:get_categories"] == 7.5
        assert snap["stages_ms"]["mcp_tools_total"] == 20.0
        assert snap["mcp"]["tools"] == [
            {"name": "search_products", "outcome": "success"},
            {"name": "get_categories", "outcome": "success"},
        ]
    finally:
        reset_ai_metrics(token)


def test_rag_hybrid_counts_and_embedding_model_are_privacy_safe():
    token = bind_ai_metrics("corr-rag-hybrid")
    try:
        set_metrics_route("rag")
        record_rag_retrieval(
            strategy="hybrid",
            chunks_retrieved=5,
            chunks_selected=2,
            embedding_model="nomic-embed-text",
            index_status="ok",
        )
        record_rag_rerank(mode="simple", fallback=False)
        record_rag_citation_status("kept")
        snap = snapshot_ai_metrics()
        assert snap["rag"]["retrieval_strategy"] == "hybrid"
        assert snap["rag"]["chunks_retrieved"] == 5
        assert snap["rag"]["chunks_selected"] == 2
        assert snap["rag"]["embedding_model"] == "nomic-embed-text"
        assert snap["rag"]["index_status"] == "ok"
        assert snap["rag"]["rerank_mode"] == "simple"
        assert snap["rag"]["rerank_fallback"] is False
        assert snap["rag"]["citation_status"] == "kept"
        serialized = str(snap)
        assert "How long is shipping?" not in serialized
        assert "Standard shipping takes 3 to 5 days" not in serialized
        assert "page_content" not in serialized
    finally:
        reset_ai_metrics(token)


def test_rag_empty_retrieval_records_zero_chunks():
    token = bind_ai_metrics("corr-rag-empty")
    try:
        record_rag_retrieval(
            strategy="vector",
            chunks_retrieved=0,
            chunks_selected=0,
            embedding_model="nomic-embed-text",
            index_status="ok",
        )
        snap = snapshot_ai_metrics()
        assert snap["rag"]["retrieval_strategy"] == "vector"
        assert snap["rag"]["chunks_retrieved"] == 0
        assert snap["rag"]["chunks_selected"] == 0
        assert snap["rag"]["embedding_model"] == "nomic-embed-text"
    finally:
        reset_ai_metrics(token)


def test_rag_rerank_fallback_flag():
    token = bind_ai_metrics("corr-rerank-fallback")
    try:
        record_rag_rerank(mode="llm", fallback=True)
        snap = snapshot_ai_metrics()
        assert snap["rag"]["rerank_mode"] == "llm"
        assert snap["rag"]["rerank_fallback"] is True
    finally:
        reset_ai_metrics(token)


def test_mcp_outcome_includes_name_without_arguments():
    token = bind_ai_metrics("corr-mcp-outcome")
    try:
        record_mcp_tool_durations(
            [
                {
                    "tool": "search_products",
                    "ok": False,
                    "duration_ms": 3.0,
                    "outcome": "invalid_args",
                    "content": "Invalid arguments for search_products: page_size",
                }
            ]
        )
        snap = snapshot_ai_metrics()
        assert snap["mcp"]["tools"] == [
            {"name": "search_products", "outcome": "invalid_args"}
        ]
        serialized = str(snap)
        assert "page_size" not in serialized
        assert "Invalid arguments" not in serialized
    finally:
        reset_ai_metrics(token)


def test_agent_task_count_and_status():
    token = bind_ai_metrics("corr-agent")
    try:
        set_metrics_route("agent")
        record_agent_metrics(
            plan_status="valid",
            task_count=2,
            approval_required=False,
            execution_status="none",
        )
        snap = snapshot_ai_metrics()
        assert snap["agent"]["plan_status"] == "valid"
        assert snap["agent"]["task_count"] == 2
        assert snap["agent"]["approval_required"] is False
        assert snap["agent"]["execution_status"] == "none"
        assert "cancel order 88421" not in str(snap)
    finally:
        reset_ai_metrics(token)


def test_snapshot_and_log_fields_are_privacy_safe():
    token = bind_ai_metrics("corr-privacy")
    try:
        set_metrics_route("mcp")
        record_model_call_without_usage(role="router", model_name="qwen2.5:7b")
        record_usage_from_message(
            SimpleNamespace(
                id="ok",
                usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            ),
            role="chat",
            model_name="llama3.2:3b",
        )
        snap = snapshot_ai_metrics()
        assert set(snap.keys()) == {
            "correlation_id",
            "route",
            "prompt_version",
            "prompt_versions",
            "models",
            "stages_ms",
            "tokens",
            "model_calls",
            "tokens_complete",
            "errors",
            "calls",
        }
        assert snap["prompt_version"] == "mcp_v1"
        assert "prompt" not in snap
        assert "answer" not in snap
        assert "content" not in snap
        assert "You are a helpful" not in str(snap)
        log_line = metrics_log_fields(snap)
        assert "corr-privacy" in log_line
        assert "prompt_version=mcp_v1" in log_line
        assert "password" not in log_line
        assert "Bearer" not in log_line
        assert "roles=router,chat" in log_line
    finally:
        reset_ai_metrics(token)
