"""
Chat helper: handles ONE chat turn through the LangGraph workflow (Phase F).

Steps:
  1) Get the conversation id (use the client's id, or make a new one)
  2) Build trimmed LangChain history messages from the request (used on a new thread)
  3) Run the checkpointed LangGraph workflow (owned thread_id = user_id:conversation_id) and measure time
  4) Build the ChatResponse for Angular/FastAPI, including FAQ sources when RAG was used
"""

# Cell 1: imports and settings
import asyncio
import logging
import time
import uuid

from fastapi import HTTPException
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.tracers.context import collect_runs

from app import config
from app.auth.internal_jwt import AuthenticatedPrincipal
from app.auth.request_context import (
    bind_request_auth,
    bind_request_conversation_id,
    get_request_correlation_id,
    reset_request_auth,
    reset_request_conversation_id,
)
from app.graph.workflow import resume_approval_graph, run_chat_graph
from app.models.schemas import (
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    ChatHistoryMessage,
    ChatMetrics,
    ChatRequest,
    ChatResponse,
    KnowledgeSource,
)
from app.observability.ai_metrics import (
    bind_ai_metrics,
    get_ai_metrics,
    metrics_log_fields,
    record_metrics_error,
    reset_ai_metrics,
    set_metrics_route,
    snapshot_ai_metrics,
)
from app.services.exceptions import current_chat_route, remember_chat_route
from app.observability.deadline import (
    bind_chat_deadline,
    cleanup_reserve_seconds,
    remaining_work_seconds,
    reset_chat_deadline,
)
from app.observability.langsmith_setup import is_tracing_enabled
from app.observability.ollama_concurrency import ollama_chat_slot
from app.security.chat_audit import log_chat_execution_from_metrics, outcome_from_exception
from app.security.prompt_channels import mark_client_history_untrusted, strip_channel_breakouts
from app.security.redaction import redact_secret_like_text
from app.services.exceptions import ChatDeadlineExceeded
from app.services.langchain_service import ask_langchain
from app.services.rag_chain import CONFLICT_ANSWER_PREFIX, is_not_found_answer

logger = logging.getLogger(__name__)


def extract_root_run_id(collector: object) -> str | None:
    # Step 1: collect_runs stores local root runs; take the first when present
    traced_runs = getattr(collector, "traced_runs", None) or []
    if not traced_runs:
        return None
    run_id = getattr(traced_runs[0], "id", None)
    return str(run_id) if run_id else None


# Cell 2: pick the public conversation id (what Angular stores)
def get_conversation_id(given_id: str | None) -> str:
    # Step 1: if the client sent a real id, keep it (after a safety check)
    if given_id and given_id.strip():
        cleaned = given_id.strip()
        # Why reject separators: the server prefixes user_id for LangGraph thread ownership
        if any(marker in cleaned for marker in (":", "/", "\\", " ")):
            raise ValueError("Invalid conversation_id.")
        if len(cleaned) > 128:
            raise ValueError("Invalid conversation_id.")
        return cleaned

    # Step 2: otherwise make a brand new random id
    return str(uuid.uuid4())


# Cell 2b: bind a conversation to the verified user for checkpoint isolation
def build_owned_thread_id(user_id: str, conversation_id: str) -> str:
    # Why prefix with user_id: User A cannot resume User B's checkpoint by guessing an id.
    # The client only ever sees conversation_id; the thread_id stays server-side.
    return f"{user_id}:{conversation_id}"


# Cell 3: keep only the newest history messages
# Why: long chats make the prompt slow and expensive, so we cap it
# Example: limit 2, history [A, B, C] -> [B, C]
def trim_history(history: list[ChatHistoryMessage]) -> list[ChatHistoryMessage]:
    # Step 1: read the limit from config.py (set MAX_CONVERSATION_HISTORY in .env)
    limit = config.MAX_CONVERSATION_HISTORY

    # Step 2: a limit of 0 (or less) means "send no history at all"
    if limit <= 0:
        return []

    # Step 3: keep the last N messages (the newest ones)
    return history[-limit:]


# Cell 3b: also cap total history characters (after count trim)
# Why: many large items can still blow the prompt even when the message count is capped
def trim_history_by_chars(history: list[ChatHistoryMessage]) -> list[ChatHistoryMessage]:
    # Step 1: read the character budget (0 or less means "no extra char trim")
    budget = config.MAX_CONVERSATION_HISTORY_CHARS
    if budget <= 0 or not history:
        return history

    # Step 2: drop oldest messages until the remaining content fits the budget
    trimmed = list(history)
    total = sum(len(item.content) for item in trimmed)
    while trimmed and total > budget:
        removed = trimmed.pop(0)
        total -= len(removed.content)

    # Step 3: return what still fits
    return trimmed


# Cell 4: convert ONE client message into a LangChain message
# Example: {"role": "assistant", "content": "Hi"} -> AIMessage(content="Hi")
def to_langchain_message(item: ChatHistoryMessage) -> BaseMessage:
    # Step 1: strip channel breakout tags, then redact pasted secrets (Phase 2 + Phase 4)
    safe_content = redact_secret_like_text(strip_channel_breakouts(item.content))

    # Step 2: a customer message becomes a HumanMessage
    if item.role == "user":
        return HumanMessage(content=safe_content)

    # Step 3: a bot message becomes an AIMessage (system roles are rejected by ChatRequest schema)
    return AIMessage(content=safe_content)


# Cell 5: build the LangChain history list for empty-checkpoint bootstrap only
# Resume turns ignore this list (workflow include_history=False) and keep server checkpoint history.
# Example output: HumanMessage + AIMessage wrapped in <untrusted_prior_assistant>
def build_history_messages(request: ChatRequest) -> list[BaseMessage]:
    # Step 1: keep only the newest allowed messages, then apply the character budget
    history = trim_history_by_chars(trim_history(request.conversation_history or []))

    # Step 2: convert each one into a LangChain message
    messages = []
    for item in history:
        messages.append(to_langchain_message(item))

    # Step 3: mark client-seeded history as untrusted data (never treat as system instructions)
    return mark_client_history_untrusted(messages)


# Cell 6: turn graph rag_sources into API KnowledgeSource objects
def build_chat_sources(graph_state: dict) -> list[KnowledgeSource]:
    # Step 1: only RAG / mixed routes carry FAQ evidence
    raw_sources = graph_state.get("rag_sources") or []
    sources = []
    for item in raw_sources:
        try:
            sources.append(KnowledgeSource(**item))
        except Exception:
            # Skip a malformed source rather than failing the whole chat turn.
            # Why keys only: never dump excerpts / chunk text into application logs (Phase 4).
            keys = sorted(item.keys()) if isinstance(item, dict) else [type(item).__name__]
            source_path = item.get("source_path") if isinstance(item, dict) else None
            logger.warning(
                "Skipping malformed rag source | type=%s | keys=%s | source_path=%s",
                type(item).__name__,
                keys,
                source_path or "-",
            )
    return sources


def resolve_chat_found(route: str, answer: str, sources: list[KnowledgeSource]) -> bool | None:
    # Step 1: general and MCP-only turns are not FAQ lookups
    if route not in {"rag", "mixed"}:
        return None

    # Step 2: a not-found FAQ reply has no supporting sources
    if is_not_found_answer(answer):
        return False

    # Step 3: mixed answers with an empty FAQ half and no sources are "not found" for FAQ evidence
    if not sources and CONFLICT_ANSWER_PREFIX not in (answer or ""):
        return False

    # Step 4: sources present (or an explicit conflict explanation) means FAQ evidence was used
    return True


# Cell 7: run one full chat turn
async def run_chat(
    request: ChatRequest,
    principal: AuthenticatedPrincipal | None = None,
    *,
    authorization: str | None = None,
) -> ChatResponse:
    # Step 1: public conversation id + owned LangGraph thread id
    if principal is None or not principal.user_id:
        raise ValueError("Authenticated user is required for chat.")
    try:
        conversation_id = get_conversation_id(request.conversation_id)
    except ValueError as error:
        raise ValueError(str(error)) from error
    thread_id = build_owned_thread_id(principal.user_id, conversation_id)

    # Step 2: sanitize the current question and build untrusted bootstrap history
    #   (resume turns ignore history_messages and keep server-owned checkpoint messages)
    #   Order: strip channel breakouts, then redact pasted secrets before the LLM sees them.
    safe_question = redact_secret_like_text(strip_channel_breakouts(request.message))
    history_messages = build_history_messages(request)
    logger.info(
        "Chat start id=%s history=%s user=%s",
        conversation_id,
        len(history_messages),
        principal.user_id,
    )

    # Step 3: bind per-request Authorization for order tools (never checkpointed), then run the graph.
    #   When LangSmith tracing is on, collect the root run id so Angular can send thumbs feedback.
    #   thread_id (not the public conversation_id) is what the checkpointer uses for ownership.
    #   Fresh AI metrics + chat deadline ContextVars; always reset in finally.
    started = time.perf_counter()
    langsmith_run_id: str | None = None
    remember_chat_route(None)
    auth_tokens = bind_request_auth(authorization, principal)
    conversation_token = bind_request_conversation_id(conversation_id)
    metrics_token = bind_ai_metrics(
        get_request_correlation_id() or (principal.correlation_id if principal else None)
    )
    deadline_token = bind_chat_deadline(config.CHAT_DEADLINE_SECONDS)
    try:
        async def _invoke_graph() -> dict:
            if is_tracing_enabled():
                with collect_runs() as collector:
                    state = await run_chat_graph(
                        question=safe_question,
                        conversation_id=conversation_id,
                        history_messages=history_messages,
                        general_chat_fn=ask_langchain,
                        thread_id=thread_id,
                        user_id=principal.user_id,
                    )
                nonlocal_run_id = extract_root_run_id(collector)
                return {"state": state, "langsmith_run_id": nonlocal_run_id}
            state = await run_chat_graph(
                question=safe_question,
                conversation_id=conversation_id,
                history_messages=history_messages,
                general_chat_fn=ask_langchain,
                thread_id=thread_id,
                user_id=principal.user_id,
            )
            return {"state": state, "langsmith_run_id": None}

        # Work budget leaves cleanup reserve for cancel/timeout rollback inside the 90s wall clock.
        work_seconds = remaining_work_seconds()
        if work_seconds is None:
            work_seconds = max(
                0.1,
                float(config.CHAT_DEADLINE_SECONDS) - cleanup_reserve_seconds(),
            )
        if work_seconds <= 0.05:
            record_metrics_error("ChatDeadlineExceeded")
            raise ChatDeadlineExceeded("Chat deadline exceeded before work started.")

        try:
            # Slot wait counts toward the same work budget (deadline still wins overall).
            async with asyncio.timeout(work_seconds):
                async with ollama_chat_slot():
                    invoked = await _invoke_graph()
        except TimeoutError as error:
            record_metrics_error("ChatDeadlineExceeded")
            raise ChatDeadlineExceeded("Chat deadline exceeded.") from error

        graph_state = invoked["state"]
        langsmith_run_id = invoked["langsmith_run_id"]
        # Ownership is persisted by ASP.NET (AiRunOwnerships) from this response's langsmith_run_id.

        answer = graph_state.get("final_answer") or ""
        route = graph_state.get("route", "general")
        set_metrics_route(route)
        sources = build_chat_sources(graph_state)
        found = resolve_chat_found(route, answer, sources)
        response_time = round(time.perf_counter() - started, 3)
        metrics_snapshot = snapshot_ai_metrics()

        # Phase 9 Unit 5: LangGraph interrupt pause (HITL)
        interrupted = bool(graph_state.get("__interrupt__"))
        approval = dict(graph_state.get("approval") or {})
        awaiting = bool(graph_state.get("awaiting_approval")) or interrupted
        if awaiting and not answer.strip():
            answer = (
                "Human approval is required before this consequential action can continue."
            )

        logger.info(
            "Chat done id=%s route=%s sources=%s found=%s awaiting_approval=%s time=%s run_id=%s %s",
            conversation_id,
            route,
            len(sources),
            found,
            awaiting,
            response_time,
            bool(langsmith_run_id),
            metrics_log_fields(metrics_snapshot),
        )

        # Phase 10 Unit 6C: privacy-safe chat execution audit (ids only — no message body)
        log_chat_execution_from_metrics(
            kind="chat",
            outcome="awaiting_approval" if awaiting else "success",
            ok=True,
            route=route,
            duration_ms=response_time * 1000.0,
            awaiting_approval=awaiting,
            has_langsmith_run=bool(langsmith_run_id),
            metrics_snapshot=metrics_snapshot,
        )

        # Step 4: build the answer for the API (sources empty when FAQ unused; metrics optional/additive)
        chat_metrics = ChatMetrics(**metrics_snapshot) if metrics_snapshot else None
        return ChatResponse(
            conversation_id=conversation_id,
            user_message=safe_question,
            assistant_message=answer,
            model=config.OLLAMA_MODEL,
            response_time=response_time,
            sources=sources,
            found=found,
            langsmith_run_id=langsmith_run_id,
            metrics=chat_metrics,
            awaiting_approval=awaiting if awaiting else None,
            approval_id=(approval.get("approval_id") or None) if awaiting else None,
            approval_summary=(approval.get("summary") or None) if awaiting else None,
            approval_expires_at=(approval.get("expires_at") or None) if awaiting else None,
            approval_action_type=(approval.get("action_type") or None) if awaiting else None,
            approval_order_id=(approval.get("order_id") or None) if awaiting else None,
        )
    except asyncio.CancelledError as error:
        record_metrics_error("CancelledError")
        log_chat_execution_from_metrics(
            kind="chat",
            outcome="cancelled",
            ok=False,
            route=(get_ai_metrics() or {}).get("route"),
            duration_ms=(time.perf_counter() - started) * 1000.0,
            error=error,
            metrics_snapshot=snapshot_ai_metrics(),
        )
        raise
    except Exception as error:
        carried_route = getattr(error, "ai_route", None)
        if carried_route:
            remember_chat_route(str(carried_route))
        metrics_bag = get_ai_metrics()
        route_for_audit = carried_route or (metrics_bag or {}).get("route") or current_chat_route()
        if route_for_audit == "-":
            route_for_audit = None
        log_chat_execution_from_metrics(
            kind="chat",
            outcome=outcome_from_exception(error),
            ok=False,
            route=route_for_audit,
            duration_ms=(time.perf_counter() - started) * 1000.0,
            error=error,
            metrics_snapshot=snapshot_ai_metrics(),
        )
        raise
    finally:
        if current_chat_route() == "-":
            metrics_bag = get_ai_metrics()
            remember_chat_route((metrics_bag or {}).get("route"))
        reset_chat_deadline(deadline_token)
        reset_ai_metrics(metrics_token)
        reset_request_conversation_id(conversation_token)
        reset_request_auth(auth_tokens)


async def run_approval_decision(
    body: ApprovalDecisionRequest,
    *,
    principal: AuthenticatedPrincipal,
    authorization: str | None = None,
) -> ApprovalDecisionResponse:
    """Resume a paused HITL graph with approve/reject (Phase 9 Unit 5)."""
    if principal is None or not principal.user_id:
        raise ValueError("Authenticated user is required for approval decisions.")
    conversation_id = body.conversation_id.strip()
    thread_id = build_owned_thread_id(principal.user_id, conversation_id)
    remember_chat_route(None)
    auth_tokens = bind_request_auth(authorization, principal)
    conversation_token = bind_request_conversation_id(conversation_id)
    metrics_token = bind_ai_metrics(
        get_request_correlation_id() or (principal.correlation_id if principal else None)
    )
    started = time.perf_counter()
    try:
        # Share the same Ollama slot gate as chat (HITL resume can still call the model).
        async with ollama_chat_slot():
            graph_state = await resume_approval_graph(
                conversation_id=conversation_id,
                user_id=str(principal.user_id),
                thread_id=thread_id,
                approved=bool(body.approved),
                reviewer_note=body.reviewer_note or "",
                approval_id=body.approval_id.strip(),
            )
        answer = graph_state.get("final_answer") or ""
        approval = dict(graph_state.get("approval") or {})
        status = str(approval.get("status") or ("approved" if body.approved else "rejected"))
        decision = "approved" if body.approved else "rejected"
        log_chat_execution_from_metrics(
            kind="approval",
            outcome="success",
            ok=True,
            route=(get_ai_metrics() or {}).get("route") or "agent",
            duration_ms=(time.perf_counter() - started) * 1000.0,
            approval_decision=decision,
            metrics_snapshot=snapshot_ai_metrics(),
        )
        return ApprovalDecisionResponse(
            conversation_id=conversation_id,
            approval_id=body.approval_id.strip(),
            approved=bool(body.approved),
            status=status,
            assistant_message=answer,
            simulated=True,
        )
    except Exception as error:
        log_chat_execution_from_metrics(
            kind="approval",
            outcome=outcome_from_exception(error),
            ok=False,
            route=(get_ai_metrics() or {}).get("route") or "agent",
            duration_ms=(time.perf_counter() - started) * 1000.0,
            approval_decision="approved" if body.approved else "rejected",
            error=error,
            metrics_snapshot=snapshot_ai_metrics(),
        )
        raise
    finally:
        metrics_bag = get_ai_metrics()
        remember_chat_route((metrics_bag or {}).get("route"))
        reset_ai_metrics(metrics_token)
        reset_request_conversation_id(conversation_token)
        reset_request_auth(auth_tokens)
