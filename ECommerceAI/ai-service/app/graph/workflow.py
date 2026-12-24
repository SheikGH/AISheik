"""
LangGraph StateGraph assembly, checkpointing, and execution entrypoint (Phase F + Hardening Phase 4).

Complete workflow:
  START
    -> understand_question
    -> route_question
       --(conditional edge: select_route_edge)-->
         "general" -> generate_final_answer -> END
         "rag"     -> rag_retrieval -> combine_results -> generate_final_answer -> END
         "mcp"     -> mcp_tool_execution -> combine_results -> generate_final_answer -> END
         "mixed"   -> rag_retrieval -> mcp_tool_execution -> combine_results -> generate_final_answer -> END
         "agent"   -> plan_workflow
                       --(HITL consequential)--> prepare_approval -> human_approval
                            --approve--> execute_simulated -> final
                            --reject--> reject_action -> final
                       --(valid + tool exec)--> execute_agent_tools -> final
                       --(else)--> generate_final_answer -> END

Checkpointing:
  - Saver comes from app.graph.checkpointer (memory or sqlite via FastAPI lifespan).
  - Checkpoint key is the server-owned thread_id = "{user_id}:{conversation_id}".
  - Ownership is validated with aget_state BEFORE ainvoke (fail closed on mismatch).
"""

# Cell 1: imports
import asyncio
import logging
from typing import Any

from langchain_core.messages import BaseMessage, RemoveMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.auth.request_context import get_request_correlation_id
from app.services.exceptions import current_chat_route
from app.graph.checkpointer import get_checkpointer, reset_checkpointer, set_checkpointer_for_tests
from app.graph.nodes import (
    GeneralChatFn,
    combine_results_node,
    execute_agent_tools_node,
    execute_simulated_action_node,
    generate_final_answer_node,
    human_approval_node,
    mcp_tool_execution_node,
    plan_workflow_node,
    prepare_approval_node,
    rag_retrieval_node,
    reject_action_node,
    route_question_node,
    select_after_approval,
    select_after_plan_edge,
    select_after_rag_edge,
    select_route_edge,
    understand_question_node,
)
from app.graph.state import ChatGraphState, build_initial_turn_state
from app.graph.thread_locks import owned_thread_checkpoint_lock
from app.observability.deadline import cleanup_reserve_seconds, remaining_deadline_seconds
from app.observability.langsmith_setup import (
    attach_parent_callbacks,
    build_graph_run_config,
    build_langchain_config,
    extract_parent_trace_config,
)
from app.services.langchain_service import ask_langchain

logger = logging.getLogger(__name__)

# Re-export for tests that imported these from workflow
__all__ = [
    "CheckpointOwnershipError",
    "build_chat_graph",
    "get_checkpointer",
    "get_conversation_checkpoint",
    "reset_checkpointer",
    "rollback_failed_turn",
    "run_chat_graph",
    "set_checkpointer_for_tests",
    "validate_owned_thread_id",
]


class CheckpointOwnershipError(PermissionError):
    """Checkpoint exists but is missing, mismatched, or unverifiable for this user."""


# Cell 2: owned thread_id must match verified user + public conversation_id
def validate_owned_thread_id(
    *,
    thread_id: str | None,
    user_id: str | None,
    conversation_id: str,
) -> str:
    if not user_id or not str(user_id).strip():
        raise ValueError("Authenticated user_id is required for checkpoint access.")
    if not thread_id or not str(thread_id).strip():
        raise ValueError("Owned thread_id is required for checkpoint access.")
    if not conversation_id or not str(conversation_id).strip():
        raise ValueError("conversation_id is required for checkpoint access.")

    cleaned_user = str(user_id).strip()
    cleaned_thread = str(thread_id).strip()
    cleaned_conversation = str(conversation_id).strip()
    expected = f"{cleaned_user}:{cleaned_conversation}"
    if cleaned_thread != expected:
        raise ValueError("Owned thread_id does not match authenticated user and conversation.")
    return cleaned_thread


def _deny_checkpoint_ownership(
    *,
    reason: str,
    user_id: str,
    conversation_id: str,
    owned_thread_id: str | None = None,
) -> None:
    # Audit only: never log message contents, JWTs, or prompt text
    logger.warning(
        "Checkpoint ownership denied | reason=%s | user_id=%s | conversation_id=%s | thread_id=%s",
        reason,
        user_id,
        conversation_id,
        owned_thread_id or "",
    )
    if reason == "unverifiable":
        raise CheckpointOwnershipError(
            "Conversation checkpoint ownership could not be verified."
        )
    raise CheckpointOwnershipError(
        "Conversation checkpoint ownership does not match the authenticated user."
    )


def assert_checkpoint_owner_before_resume(
    snapshot: Any,
    user_id: str,
    *,
    conversation_id: str,
    owned_thread_id: str | None = None,
) -> bool:
    """
    Inspect a checkpoint snapshot BEFORE ainvoke.

    Returns True when the thread already has messages and may be resumed.
    Raises CheckpointOwnershipError when ownership is missing, blank, or mismatched.
    """
    expected_user = (user_id or "").strip()
    expected_conversation = (conversation_id or "").strip()
    if not expected_user or not expected_conversation:
        _deny_checkpoint_ownership(
            reason="unverifiable",
            user_id=expected_user or "",
            conversation_id=expected_conversation or "",
            owned_thread_id=owned_thread_id,
        )

    if not snapshot or not getattr(snapshot, "values", None):
        return False

    values = snapshot.values or {}
    messages = values.get("messages") or []
    stored_user = (values.get("user_id") or "").strip()
    stored_conversation = (values.get("conversation_id") or "").strip()

    # No messages yet: allow a new turn, but refuse if a foreign owner stamp is already present
    if not messages:
        if stored_user and stored_user != expected_user:
            _deny_checkpoint_ownership(
                reason="mismatch",
                user_id=expected_user,
                conversation_id=expected_conversation,
                owned_thread_id=owned_thread_id,
            )
        return False

    # Messages present: owner + public conversation id must be present and exact
    if not stored_user or not stored_conversation:
        _deny_checkpoint_ownership(
            reason="unverifiable",
            user_id=expected_user,
            conversation_id=expected_conversation,
            owned_thread_id=owned_thread_id,
        )
    if stored_user != expected_user or stored_conversation != expected_conversation:
        _deny_checkpoint_ownership(
            reason="mismatch",
            user_id=expected_user,
            conversation_id=expected_conversation,
            owned_thread_id=owned_thread_id,
        )
    return True


# Cell 3: build and compile the StateGraph with a checkpointer
def build_chat_graph(
    general_chat_fn: GeneralChatFn | None = None,
    checkpointer: Any | None = None,
):
    chat_fn = general_chat_fn or ask_langchain
    saver = checkpointer if checkpointer is not None else get_checkpointer()

    async def final_answer_node(
        state: ChatGraphState,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        conversation_id = state.get("conversation_id") or "unknown"

        parent_config = extract_parent_trace_config(
            dict(config) if config is not None else None
        )

        async def chat_with_tracing(history: list[BaseMessage], question: str) -> str:
            if chat_fn is ask_langchain:
                child_config = build_langchain_config(
                    run_name="langchain_general_chat",
                    conversation_id=conversation_id,
                    tags=["general-chat"],
                )
                child_config = attach_parent_callbacks(child_config, parent_config)
                return await ask_langchain(
                    history,
                    question,
                    conversation_id=conversation_id,
                    run_config=child_config,
                )
            return await chat_fn(history, question)

        try:
            return await generate_final_answer_node(
                state,
                general_chat_fn=chat_with_tracing,
                parent_config=parent_config,
            )
        except Exception as error:
            # LangGraph runs nodes in a copied context, so the route is carried on the error.
            route = state.get("route")
            if route and not getattr(error, "ai_route", None):
                setattr(error, "ai_route", str(route))
            raise

    builder = StateGraph(ChatGraphState)

    builder.add_node("understand_question", understand_question_node)
    builder.add_node("route_question", route_question_node)
    builder.add_node("plan_workflow", plan_workflow_node)
    builder.add_node("execute_agent_tools", execute_agent_tools_node)
    builder.add_node("prepare_approval", prepare_approval_node)
    builder.add_node("human_approval", human_approval_node)
    builder.add_node("execute_simulated", execute_simulated_action_node)
    builder.add_node("reject_action", reject_action_node)
    builder.add_node("rag_retrieval", rag_retrieval_node)
    builder.add_node("mcp_tool_execution", mcp_tool_execution_node)
    builder.add_node("combine_results", combine_results_node)
    builder.add_node("generate_final_answer", final_answer_node)

    builder.add_edge(START, "understand_question")
    builder.add_edge("understand_question", "route_question")

    builder.add_conditional_edges(
        "route_question",
        select_route_edge,
        {
            "general": "generate_final_answer",
            "rag": "rag_retrieval",
            "mcp": "mcp_tool_execution",
            "mixed": "rag_retrieval",
            "agent": "plan_workflow",
        },
    )
    builder.add_conditional_edges(
        "plan_workflow",
        select_after_plan_edge,
        {
            "execute_agent_tools": "execute_agent_tools",
            "prepare_approval": "prepare_approval",
            "generate_final_answer": "generate_final_answer",
        },
    )
    builder.add_edge("execute_agent_tools", "generate_final_answer")
    builder.add_edge("prepare_approval", "human_approval")
    builder.add_conditional_edges(
        "human_approval",
        select_after_approval,
        {
            "execute_simulated": "execute_simulated",
            "reject_action": "reject_action",
        },
    )
    builder.add_edge("execute_simulated", "generate_final_answer")
    builder.add_edge("reject_action", "generate_final_answer")

    builder.add_conditional_edges(
        "rag_retrieval",
        select_after_rag_edge,
        {
            "combine_results": "combine_results",
            "mcp_tool_execution": "mcp_tool_execution",
        },
    )

    builder.add_edge("mcp_tool_execution", "combine_results")
    builder.add_edge("combine_results", "generate_final_answer")
    builder.add_edge("generate_final_answer", END)

    return builder.compile(checkpointer=saver)


# Cell 4: inspect saved checkpoint state for an owned thread (never a raw public conversation_id)
async def get_conversation_checkpoint(
    *,
    owned_thread_id: str,
    checkpointer: Any | None = None,
) -> dict[str, Any]:
    if not owned_thread_id or not str(owned_thread_id).strip():
        raise ValueError("owned_thread_id is required.")
    if ":" not in owned_thread_id:
        raise ValueError("owned_thread_id must be '{user_id}:{conversation_id}'.")

    graph = build_chat_graph(checkpointer=checkpointer)
    thread_config = {"configurable": {"thread_id": owned_thread_id.strip()}}
    snapshot = await graph.aget_state(thread_config)

    if snapshot and snapshot.values:
        return dict(snapshot.values)
    return {}


def graph_trace_metadata(user_id: str) -> dict[str, str]:
    """Safe LangGraph metadata: owner id plus the API correlation id when one is bound."""
    metadata = {"user_id": user_id}
    correlation_id = get_request_correlation_id()
    if correlation_id:
        metadata["correlation_id"] = correlation_id
    return metadata


# Cell 5: execute one chat turn through the checkpointed StateGraph
async def run_chat_graph(
    question: str,
    conversation_id: str,
    history_messages: list[BaseMessage] | None = None,
    general_chat_fn: GeneralChatFn | None = None,
    checkpointer: Any | None = None,
    thread_id: str | None = None,
    user_id: str | None = None,
) -> ChatGraphState:
    # Step 1: require server-owned thread id (no public-id fallback)
    owned_thread_id = validate_owned_thread_id(
        thread_id=thread_id,
        user_id=user_id,
        conversation_id=conversation_id,
    )
    assert user_id is not None  # validated above

    # Step 2: serialize ownership peek + ainvoke + rollback for THIS owned thread only
    async with owned_thread_checkpoint_lock(owned_thread_id):
        # Step 3: compile the workflow graph with checkpointing
        graph = build_chat_graph(general_chat_fn=general_chat_fn, checkpointer=checkpointer)

        # Step 4: LangSmith/LangGraph config keyed by owned thread_id only.
        #   correlation_id is the API TraceIdentifier already stored on this request.
        graph_config = build_graph_run_config(
            conversation_id,
            thread_id=owned_thread_id,
            extra_metadata=graph_trace_metadata(user_id),
        )

        # Step 5: ownership gate BEFORE ainvoke — peek only, then refuse or resume
        snapshot = await graph.aget_state(graph_config)
        has_saved_messages = assert_checkpoint_owner_before_resume(
            snapshot,
            str(user_id).strip(),
            conversation_id=str(conversation_id).strip(),
            owned_thread_id=owned_thread_id,
        )

        # Step 6: build clean per-turn input state
        initial_state = build_initial_turn_state(
            conversation_id=conversation_id,
            question=question,
            history_messages=history_messages,
            include_history=not has_saved_messages,
            user_id=user_id,
        )

        logger.info(
            "Running chat graph | thread_id=%s | conversation_id=%s | resumed=%s | run_name=%s",
            owned_thread_id,
            conversation_id,
            has_saved_messages,
            graph_config.get("run_name"),
        )

        # Step 7: execute; roll back unanswered question on failure OR cancellation
        #   HITL interrupt is a successful pause — do not roll back.
        question_id = initial_state["messages"][-1].id
        try:
            return await graph.ainvoke(initial_state, config=graph_config)
        except Exception:
            await rollback_failed_turn(graph, graph_config, question_id)
            raise
        except asyncio.CancelledError:
            await rollback_failed_turn(graph, graph_config, question_id)
            raise


# Cell 5b: Phase 9 Unit 5 — resume a paused approval on the owned thread
async def resume_approval_graph(
    *,
    conversation_id: str,
    user_id: str,
    thread_id: str | None = None,
    approved: bool,
    reviewer_note: str = "",
    approval_id: str | None = None,
    checkpointer: Any | None = None,
    general_chat_fn: GeneralChatFn | None = None,
) -> dict[str, Any]:
    owned_thread_id = validate_owned_thread_id(
        thread_id=thread_id,
        user_id=user_id,
        conversation_id=conversation_id,
    )

    async with owned_thread_checkpoint_lock(owned_thread_id):
        graph = build_chat_graph(general_chat_fn=general_chat_fn, checkpointer=checkpointer)
        graph_config = build_graph_run_config(
            conversation_id,
            thread_id=owned_thread_id,
            extra_metadata=graph_trace_metadata(user_id),
        )

        snapshot = await graph.aget_state(graph_config)
        assert_checkpoint_owner_before_resume(
            snapshot,
            str(user_id).strip(),
            conversation_id=str(conversation_id).strip(),
            owned_thread_id=owned_thread_id,
        )
        if not snapshot or not getattr(snapshot, "values", None):
            raise ValueError("No paused approval workflow was found for this conversation.")

        values = snapshot.values or {}
        approval = dict(values.get("approval") or {})
        if not approval:
            raise ValueError("No approval request is pending for this conversation.")
        if approval.get("consumed"):
            raise PermissionError("This approval request was already decided and cannot be replayed.")
        expected_id = str(approval.get("approval_id") or "").strip()
        if approval_id and expected_id and str(approval_id).strip() != expected_id:
            raise PermissionError("Approval id does not match the pending request.")

        # Next tasks must still be waiting at interrupt
        next_nodes = list(getattr(snapshot, "next", ()) or ())
        if "human_approval" not in next_nodes and not next_nodes:
            # Some LangGraph versions expose interrupts via tasks; allow resume if pending status
            if approval.get("status") != "pending":
                raise ValueError("The workflow is not waiting for an approval decision.")

        logger.info(
            "Resuming approval | thread_id=%s | approval_id=%s | approved=%s",
            owned_thread_id,
            expected_id,
            approved,
        )
        return await graph.ainvoke(
            Command(
                resume={
                    "approved": bool(approved),
                    "reviewer_note": (reviewer_note or "").strip()[:500],
                    "approval_id": expected_id,
                }
            ),
            config=graph_config,
        )


async def rollback_failed_turn(graph: Any, thread_config: dict, question_id: str) -> None:
    """
    Remove the unanswered HumanMessage from the checkpoint.

    Shielded so an in-flight cancel cannot abort rollback mid-write.
    Bounded by remaining deadline reserve (or a small fallback).
    """
    reserve = cleanup_reserve_seconds()
    remaining = remaining_deadline_seconds()
    if remaining is None:
        timeout = max(1.0, reserve if reserve > 0 else 5.0)
    else:
        timeout = max(0.5, min(remaining, reserve if reserve > 0 else remaining))

    async def _do_rollback() -> None:
        await graph.aupdate_state(thread_config, {"messages": [RemoveMessage(id=question_id)]})

    try:
        await asyncio.wait_for(asyncio.shield(_do_rollback()), timeout=timeout)
    except TimeoutError:
        logger.error(
            "Checkpoint rollback timed out | category=checkpoint_failure correlation=%s route=%s",
            get_request_correlation_id() or "-",
            current_chat_route(),
        )
        raise
    except Exception:
        logger.exception(
            "Checkpoint rollback failed | category=checkpoint_failure correlation=%s route=%s",
            get_request_correlation_id() or "-",
            current_chat_route(),
        )
        raise

    logger.info(
        "Rolled back unanswered question from thread_id=%s",
        thread_config["configurable"]["thread_id"],
    )
