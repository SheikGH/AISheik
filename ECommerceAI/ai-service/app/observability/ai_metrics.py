"""
Per-request AI metrics (Phase 8 Unit 3 + Phase 10 Units 4B/4C).

What this file does:
  1) Holds a fresh metrics bag in a ContextVar for one AI request
  2) Records stage durations in milliseconds
  3) Records actual Ollama/LangChain token usage only (never estimates)
  4) Records safe RAG / MCP / agent counters (counts and labels only)
  5) Records model role + configured model name per call (Unit 4C)
  6) Snapshots a privacy-safe dict for ChatResponse.metrics and logs

Rules:
  - Bind at the start of each chat request and reset in finally
  - Do not store prompts, answers, tool payloads, chunk text, or PII
  - Missing usage metadata stays null / tokens_complete=false
  - Embedding calls record role/model/duration only — they never invent tokens
  - Nested stage times must not be summed (rag_retrieve already includes children)
"""

# Cell 1: imports
import time
from contextlib import contextmanager
from contextvars import ContextVar, Token
from types import SimpleNamespace
from typing import Any

from app.governance.prompt_versions import (
    PROMPT_VERSION_BY_ROLE,
    configured_model_metadata,
    prompt_version_for_route,
)

# Cell 2: request-scoped metrics bag (None outside a chat request)
_metrics_ctx: ContextVar[dict[str, Any] | None] = ContextVar("ai_metrics_ctx", default=None)


# Cell 3: create an empty metrics bag for one request
def new_metrics_bag(*, correlation_id: str | None = None) -> dict[str, Any]:
    return {
        "correlation_id": (correlation_id or "").strip() or None,
        "route": None,
        # Phase 10 Unit 6B: prompt/model version ids (never prompt text)
        "prompt_version": None,
        "prompt_versions": dict(PROMPT_VERSION_BY_ROLE),
        "models": configured_model_metadata(),
        "stages_ms": {},
        "tokens": {
            "prompt": None,
            "completion": None,
            "total": None,
            "source": None,
        },
        "model_calls": 0,
        "tokens_complete": True,
        "errors": [],
        "rag": {},
        "mcp": {"tools": []},
        "agent": {},
        "calls": [],
        # Internal: prevent double-counting the same AIMessage object
        "_seen_usage_ids": set(),
        "_mcp_tool_ms_recorded": False,
    }


# Cell 4: bind / reset helpers (call reset in finally)
def bind_ai_metrics(correlation_id: str | None = None) -> Token:
    return _metrics_ctx.set(new_metrics_bag(correlation_id=correlation_id))


def reset_ai_metrics(token: Token) -> None:
    _metrics_ctx.reset(token)


def get_ai_metrics() -> dict[str, Any] | None:
    return _metrics_ctx.get()


# Cell 5: simple field setters
def set_metrics_route(route: str | None) -> None:
    bag = get_ai_metrics()
    if bag is None:
        return
    cleaned = (route or "").strip() or None
    bag["route"] = cleaned
    # Primary prompt_version follows the chosen route (ids only).
    bag["prompt_version"] = prompt_version_for_route(cleaned)


def record_metrics_error(error_class: str) -> None:
    bag = get_ai_metrics()
    if bag is None:
        return
    name = (error_class or "").strip()
    if name and name not in bag["errors"]:
        bag["errors"].append(name)


# Cell 6: stage timing (milliseconds)
def add_stage_ms(stage: str, duration_ms: float) -> None:
    bag = get_ai_metrics()
    if bag is None:
        return
    key = (stage or "").strip()
    if not key:
        return
    # Accumulate when the same stage runs more than once in a turn
    previous = float(bag["stages_ms"].get(key) or 0.0)
    bag["stages_ms"][key] = round(previous + float(duration_ms), 3)


@contextmanager
def stage_timer(stage: str):
    """Measure a code block and add its duration to stages_ms.

    Yields a namespace with ``duration_ms`` filled in the finally block so callers
    can attach the same timing to a model-call record.
    """
    started = time.perf_counter()
    timed = SimpleNamespace(duration_ms=0.0)
    try:
        yield timed
    finally:
        timed.duration_ms = (time.perf_counter() - started) * 1000.0
        add_stage_ms(stage, timed.duration_ms)


def _append_model_call(
    bag: dict[str, Any],
    *,
    role: str,
    model_name: str | None,
    duration_ms: float | None = None,
) -> None:
    cleaned_role = (role or "").strip().lower()
    if not cleaned_role:
        return
    entry: dict[str, Any] = {
        "role": cleaned_role,
        "model": (model_name or "").strip() or None,
    }
    if duration_ms is not None:
        entry["duration_ms"] = round(float(duration_ms), 3)
    calls = bag.setdefault("calls", [])
    if isinstance(calls, list):
        calls.append(entry)


# Cell 7: actual token usage only (from AIMessage.usage_metadata)
def _usage_identity(message: Any) -> str | None:
    # Prefer stable message id when LangChain provides one
    message_id = getattr(message, "id", None)
    if message_id:
        return f"id:{message_id}"
    usage = getattr(message, "usage_metadata", None)
    if usage is None:
        return None
    # Fall back to object identity so the same message is not counted twice
    return f"obj:{id(message)}"


def record_usage_from_message(
    message: Any,
    *,
    role: str = "chat",
    model_name: str | None = None,
    duration_ms: float | None = None,
) -> None:
    """
    Read usage_metadata from an AIMessage-like object.

    Expected shape: {"input_tokens": int, "output_tokens": int, "total_tokens": int}
    If metadata is missing, mark tokens_complete=False and do not invent numbers.
    Always records role + configured model name when a metrics bag is bound.
    """
    bag = get_ai_metrics()
    if bag is None:
        return

    bag["model_calls"] = int(bag.get("model_calls") or 0) + 1
    _append_model_call(bag, role=role, model_name=model_name, duration_ms=duration_ms)

    usage = getattr(message, "usage_metadata", None)
    if not isinstance(usage, dict):
        bag["tokens_complete"] = False
        return

    identity = _usage_identity(message)
    seen = bag.get("_seen_usage_ids")
    if isinstance(seen, set) and identity and identity in seen:
        # Duplicate accounting guard (model_calls already counted above)
        return
    if isinstance(seen, set) and identity:
        seen.add(identity)

    prompt = usage.get("input_tokens")
    completion = usage.get("output_tokens")
    total = usage.get("total_tokens")

    # Only accept real integers from the model stack
    if not isinstance(prompt, int) or not isinstance(completion, int):
        bag["tokens_complete"] = False
        return

    if not isinstance(total, int):
        total = prompt + completion

    tokens = bag["tokens"]
    tokens["prompt"] = int(tokens["prompt"] or 0) + prompt
    tokens["completion"] = int(tokens["completion"] or 0) + completion
    tokens["total"] = int(tokens["total"] or 0) + total
    tokens["source"] = "ollama"


def mark_tokens_incomplete() -> None:
    bag = get_ai_metrics()
    if bag is None:
        return
    bag["tokens_complete"] = False


def record_model_call_without_usage(
    *,
    role: str = "chat",
    model_name: str | None = None,
    duration_ms: float | None = None,
) -> None:
    """Count an LLM call that did not expose usage_metadata (e.g. structured router)."""
    bag = get_ai_metrics()
    if bag is None:
        return
    bag["model_calls"] = int(bag.get("model_calls") or 0) + 1
    bag["tokens_complete"] = False
    _append_model_call(bag, role=role, model_name=model_name, duration_ms=duration_ms)


def record_embedding_call(
    *,
    model_name: str | None = None,
    duration_ms: float | None = None,
) -> None:
    """
    Record an embedding model call.

    Embeddings have no chat usage_metadata. This never invents token counts and
    does not flip tokens_complete by itself.
    """
    bag = get_ai_metrics()
    if bag is None:
        return
    bag["model_calls"] = int(bag.get("model_calls") or 0) + 1
    _append_model_call(
        bag,
        role="embedding",
        model_name=model_name,
        duration_ms=duration_ms,
    )


# Cell 8: MCP tool timing — record once from collected results (avoid double aggregation)
def record_mcp_tool_durations(mcp_results: list[dict] | None) -> None:
    bag = get_ai_metrics()
    if bag is None:
        return
    if bag.get("_mcp_tool_ms_recorded"):
        return

    total_ms = 0.0
    any_tool = False
    tools: list[dict[str, str]] = []
    for item in mcp_results or []:
        if not isinstance(item, dict):
            continue
        tool_name = str(item.get("tool") or item.get("name") or item.get("tool_name") or "unknown")
        outcome = item.get("outcome")
        if outcome is None:
            outcome = "success" if item.get("ok") else "error"
        tools.append({"name": tool_name, "outcome": str(outcome)})

        duration = item.get("duration_ms")
        if duration is None:
            continue
        any_tool = True
        total_ms += float(duration)
        add_stage_ms(f"mcp_tool:{tool_name}", float(duration))

    mcp_block = bag.setdefault("mcp", {"tools": []})
    if isinstance(mcp_block, dict):
        mcp_block["tools"] = tools

    if any_tool:
        add_stage_ms("mcp_tools_total", total_ms)
        bag["_mcp_tool_ms_recorded"] = True


# Cell 8b: RAG / agent counters (labels and integers only — never chunk text)
def _rag_block(bag: dict[str, Any]) -> dict[str, Any]:
    block = bag.setdefault("rag", {})
    if not isinstance(block, dict):
        bag["rag"] = {}
        block = bag["rag"]
    return block


def record_rag_retrieval(
    *,
    strategy: str,
    chunks_retrieved: int,
    chunks_selected: int,
    embedding_model: str | None = None,
    index_status: str | None = "ok",
) -> None:
    """Store hybrid/vector strategy and chunk counts after retrieval (no document bodies)."""
    bag = get_ai_metrics()
    if bag is None:
        return
    rag = _rag_block(bag)
    cleaned_strategy = (strategy or "").strip().lower()
    if cleaned_strategy in {"hybrid", "vector"}:
        rag["retrieval_strategy"] = cleaned_strategy
    rag["chunks_retrieved"] = max(0, int(chunks_retrieved))
    rag["chunks_selected"] = max(0, int(chunks_selected))
    if embedding_model and str(embedding_model).strip():
        rag["embedding_model"] = str(embedding_model).strip()
    if index_status in {"ok", "needs_reindex"}:
        rag["index_status"] = index_status


def record_rag_rerank(*, mode: str | None, fallback: bool) -> None:
    bag = get_ai_metrics()
    if bag is None:
        return
    rag = _rag_block(bag)
    cleaned = (mode or "").strip().lower()
    if cleaned:
        rag["rerank_mode"] = cleaned
    rag["rerank_fallback"] = bool(fallback)


def record_rag_citation_status(status: str) -> None:
    bag = get_ai_metrics()
    if bag is None:
        return
    cleaned = (status or "").strip().lower()
    if cleaned not in {"kept", "recovered", "rejected"}:
        return
    _rag_block(bag)["citation_status"] = cleaned


def record_rag_index_status(status: str) -> None:
    bag = get_ai_metrics()
    if bag is None:
        return
    cleaned = (status or "").strip().lower()
    if cleaned not in {"ok", "needs_reindex"}:
        return
    _rag_block(bag)["index_status"] = cleaned


def record_agent_metrics(
    *,
    plan_status: str | None = None,
    execution_status: str | None = None,
    task_count: int | None = None,
    approval_required: bool | None = None,
) -> None:
    """Store agent plan/execution labels. Does not enable agent tool or HITL flags."""
    bag = get_ai_metrics()
    if bag is None:
        return
    agent = bag.setdefault("agent", {})
    if not isinstance(agent, dict):
        bag["agent"] = {}
        agent = bag["agent"]
    if plan_status is not None:
        cleaned = str(plan_status).strip()
        if cleaned:
            agent["plan_status"] = cleaned
    if execution_status is not None:
        cleaned = str(execution_status).strip()
        if cleaned:
            agent["execution_status"] = cleaned
    if task_count is not None:
        agent["task_count"] = max(0, int(task_count))
    if approval_required is not None:
        agent["approval_required"] = bool(approval_required)


def _snapshot_rag(bag: dict[str, Any]) -> dict[str, Any] | None:
    rag = bag.get("rag") or {}
    if not isinstance(rag, dict) or not rag:
        return None
    out: dict[str, Any] = {}
    for key in (
        "retrieval_strategy",
        "chunks_retrieved",
        "chunks_selected",
        "rerank_mode",
        "rerank_fallback",
        "citation_status",
        "embedding_model",
        "index_status",
    ):
        if key in rag and rag[key] is not None:
            out[key] = rag[key]
    return out or None


def _snapshot_mcp(bag: dict[str, Any]) -> dict[str, Any] | None:
    mcp = bag.get("mcp") or {}
    if not isinstance(mcp, dict):
        return None
    tools = []
    for item in mcp.get("tools") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        outcome = str(item.get("outcome") or "").strip()
        if not name:
            continue
        tools.append({"name": name, "outcome": outcome or "error"})
    if not tools:
        return None
    return {"tools": tools}


def _snapshot_agent(bag: dict[str, Any]) -> dict[str, Any] | None:
    agent = bag.get("agent") or {}
    if not isinstance(agent, dict) or not agent:
        return None
    out: dict[str, Any] = {}
    for key in ("plan_status", "execution_status", "task_count", "approval_required"):
        if key in agent and agent[key] is not None:
            out[key] = agent[key]
    return out or None


def _snapshot_calls(bag: dict[str, Any]) -> list[dict[str, Any]] | None:
    calls = bag.get("calls") or []
    if not isinstance(calls, list) or not calls:
        return None
    out: list[dict[str, Any]] = []
    for item in calls:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip()
        if not role:
            continue
        entry: dict[str, Any] = {
            "role": role,
            "model": item.get("model"),
        }
        if item.get("duration_ms") is not None:
            entry["duration_ms"] = float(item["duration_ms"])
        out.append(entry)
    return out or None


# Cell 9: privacy-safe snapshot for API / logs (no prompts, no PII)
def snapshot_ai_metrics() -> dict[str, Any] | None:
    bag = get_ai_metrics()
    if bag is None:
        return None

    tokens = bag.get("tokens") or {}
    prompt = tokens.get("prompt")
    completion = tokens.get("completion")
    total = tokens.get("total")
    source = tokens.get("source")

    # If no successful usage was recorded, keep token fields null
    if prompt is None and completion is None:
        token_block = {
            "prompt": None,
            "completion": None,
            "total": None,
            "source": None,
        }
        tokens_complete = False
    else:
        token_block = {
            "prompt": prompt,
            "completion": completion,
            "total": total,
            "source": source or "ollama",
        }
        tokens_complete = bool(bag.get("tokens_complete", True))

    stages = {
        str(key): float(value)
        for key, value in sorted((bag.get("stages_ms") or {}).items())
        if value is not None
    }

    snapshot: dict[str, Any] = {
        "correlation_id": bag.get("correlation_id"),
        "route": bag.get("route"),
        "stages_ms": stages,
        "tokens": token_block,
        "model_calls": int(bag.get("model_calls") or 0),
        "tokens_complete": tokens_complete,
        "errors": list(bag.get("errors") or []),
    }
    if bag.get("prompt_version"):
        snapshot["prompt_version"] = bag.get("prompt_version")
    versions = bag.get("prompt_versions") or {}
    if isinstance(versions, dict) and versions:
        snapshot["prompt_versions"] = {
            str(key): str(value)
            for key, value in versions.items()
            if str(key).strip() and str(value).strip()
        }
    models = bag.get("models") or {}
    if isinstance(models, dict) and models:
        snapshot["models"] = {
            str(key): str(value)
            for key, value in models.items()
            if str(key).strip() and value is not None and str(value).strip()
        }
    rag = _snapshot_rag(bag)
    if rag is not None:
        snapshot["rag"] = rag
    mcp = _snapshot_mcp(bag)
    if mcp is not None:
        snapshot["mcp"] = mcp
    agent = _snapshot_agent(bag)
    if agent is not None:
        snapshot["agent"] = agent
    calls = _snapshot_calls(bag)
    if calls is not None:
        snapshot["calls"] = calls
    return snapshot


def metrics_log_fields(snapshot: dict[str, Any] | None) -> str:
    """Compact log fragment — ids and numbers only."""
    if not snapshot:
        return "metrics=none"
    tokens = snapshot.get("tokens") or {}
    rag = snapshot.get("rag") or {}
    mcp = snapshot.get("mcp") or {}
    agent = snapshot.get("agent") or {}
    calls = snapshot.get("calls") or []
    models = snapshot.get("models") or {}
    mcp_tools = mcp.get("tools") if isinstance(mcp, dict) else None
    roles = ",".join(
        str(item.get("role"))
        for item in calls
        if isinstance(item, dict) and item.get("role")
    ) if isinstance(calls, list) else ""
    return (
        f"correlation={snapshot.get('correlation_id')} "
        f"route={snapshot.get('route')} "
        f"prompt_version={snapshot.get('prompt_version') or '-'} "
        f"chat_model={models.get('chat_model') if isinstance(models, dict) else None} "
        f"model_calls={snapshot.get('model_calls')} "
        f"tokens_complete={snapshot.get('tokens_complete')} "
        f"prompt_tokens={tokens.get('prompt')} "
        f"completion_tokens={tokens.get('completion')} "
        f"stages={len(snapshot.get('stages_ms') or {})} "
        f"rag_strategy={rag.get('retrieval_strategy') if isinstance(rag, dict) else None} "
        f"chunks_selected={rag.get('chunks_selected') if isinstance(rag, dict) else None} "
        f"mcp_tools={len(mcp_tools) if isinstance(mcp_tools, list) else 0} "
        f"agent_plan={agent.get('plan_status') if isinstance(agent, dict) else None} "
        f"roles={roles or '-'}"
    )
