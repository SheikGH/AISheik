"""
Typed LangGraph state definition for the E-Commerce chat workflow (Phase B + Phase 9 Unit 2–3).

What this file does:
  1) Defines ChatRoute (chat routes plus optional agent planning route)
  2) Defines RouteDecision (Pydantic schema for structured LLM routing)
  3) Defines ChatGraphState (TypedDict shared by every node in StateGraph)
  4) Builds a clean initial state dict for one chat turn so stale data from
     an earlier turn never leaks into the next turn
"""

# Cell 1: imports
import uuid
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from app.graph.plan_schema import ExecutionStatus, PlanStatus



# Cell 2: allowed routes and structured router output schema
# "agent" = Phase 9 Unit 2 planning path (no tool execution in Unit 2)
# ChatRouteDecision stays 4-way so the structured LLM router cannot invent the agent path.
ChatRoute = Literal["general", "rag", "mcp", "mixed", "agent"]
ChatRouteDecision = Literal["general", "rag", "mcp", "mixed"]


class RouteDecision(BaseModel):
    """Structured routing decision produced when the LLM classifies an ambiguous question."""

    route: ChatRouteDecision = Field(
        description=(
            "Chosen path: 'rag' for store policies/FAQ, 'mcp' for live products/prices/stock/categories, "
            "'mixed' when both policy/FAQ and live catalog are needed, or 'general' for greetings/general chat."
        )
    )
    reason: str = Field(
        default="",
        description="Short plain-English explanation of why this route was chosen.",
    )
    rag_query: str = Field(
        default="",
        description="Optional focused policy/FAQ sub-question when route is 'rag' or 'mixed'.",
    )
    mcp_query: str = Field(
        default="",
        description="Optional focused live-catalog sub-question when route is 'mcp' or 'mixed'.",
    )


# Cell 3: main workflow state (every node reads from this dict and returns partial updates)
# Why Annotated[list[BaseMessage], add_messages]:
#   add_messages is LangGraph's built-in reducer. When a node returns {"messages": [AIMessage(...)]},
#   LangGraph appends that message to the existing list instead of overwriting the whole history.
class ChatGraphState(TypedDict, total=False):
    # Conversation history in LangChain message objects (persisted across turns by a checkpointer)
    messages: Annotated[list[BaseMessage], add_messages]

    # Public conversation id returned to Angular (not necessarily the checkpoint thread_id)
    conversation_id: str

    # Verified user id from the internal JWT (never taken from the request body)
    user_id: str

    # Cleaned latest question from the customer for this turn
    user_question: str

    # Focused sub-query sent to the RAG retrieval node (equals user_question unless split)
    rag_query: str

    # Focused sub-query sent to the MCP tool-execution node (equals user_question unless split)
    mcp_query: str

    # Routing decision made by Node 2 ("general", "rag", "mcp", "mixed", or "agent")
    route: ChatRoute

    # Short human-readable explanation of why the router picked this route
    route_reason: str

    # Matching FAQ chunks returned by retrieval_service.retrieve_relevant_chunks()
    retrieved_docs: list[dict[str, Any]]

    # Source metadata built from retrieved_docs (file name, path, similarity score, excerpt)
    rag_sources: list[dict[str, Any]]

    # Structured results returned by executed MCP catalog tools
    mcp_results: list[dict[str, Any]]

    # Names of approved MCP tools invoked during this turn (e.g. ["search_products"])
    tools_used: list[str]

    # Grounded catalog answer synthesized by the MCP ToolNode subgraph (if MCP ran)
    mcp_answer: str

    # Combined, clearly separated RAG + MCP evidence passed to the final-answer node
    combined_context: str

    # Final customer-facing response produced by Node 6
    final_answer: str

    # Phase 9 Unit 2: structured plan dict (AgentPlan.model_dump) or None
    agent_plan: dict[str, Any] | None

    # Phase 9 Unit 2: plan validation status
    plan_status: PlanStatus

    # Phase 9 Unit 2: deterministic validation error codes/messages (never tool payloads)
    plan_errors: list[str]

    # Phase 9 Unit 2: clarification question when the plan cannot proceed
    clarification_question: str

    # Phase 9 Unit 3: per-task execution lifecycle records (no raw sensitive payloads)
    task_results: list[dict[str, Any]]

    # Phase 9 Unit 3: overall tool execution status for the agent path
    execution_status: ExecutionStatus

    # Phase 9 Unit 4: completed vs incomplete workflow summary (no raw payloads)
    workflow_summary: dict[str, Any] | None

    # Phase 9 Unit 5: HITL approval payload (ids + status; no secrets)
    approval: dict[str, Any] | None
    awaiting_approval: bool
    approved: bool | None

    # Safe fallback text if ChromaDB / RAG retrieval failed on this turn
    rag_error: str | None

    # Safe fallback text if the MCP server or tool execution failed on this turn
    mcp_error: str | None

    # General non-fatal workflow error note (for logging/diagnostics)
    error: str | None


# Cell 4: build a clean input state dict for one chat turn
# Why reset transient fields every turn:
#   When checkpointing is enabled, LangGraph remembers the previous turn's state.
#   Explicitly resetting retrieved_docs, mcp_results, errors, etc. prevents Turn 1 data
#   from leaking into Turn 2 while keeping conversation messages intact.
def build_initial_turn_state(
    conversation_id: str,
    question: str,
    history_messages: list[BaseMessage] | None = None,
    *,
    include_history: bool = True,
    user_id: str | None = None,
) -> ChatGraphState:
    # Step 1: build the new messages to append for this turn
    # Why an explicit id: a failed turn must be able to remove this exact message later
    turn_messages: list[BaseMessage] = []
    if include_history and history_messages:
        turn_messages.extend(history_messages)
    turn_messages.append(HumanMessage(content=question, id=str(uuid.uuid4())))

    # Step 2: return the complete per-turn state with fresh transient fields
    return {
        "messages": turn_messages,
        "conversation_id": conversation_id,
        "user_id": user_id or "",
        "user_question": question,
        "rag_query": "",
        "mcp_query": "",
        "route": "general",
        "route_reason": "",
        "retrieved_docs": [],
        "rag_sources": [],
        "mcp_results": [],
        "tools_used": [],
        "mcp_answer": "",
        "combined_context": "",
        "final_answer": "",
        "agent_plan": None,
        "plan_status": "none",
        "plan_errors": [],
        "clarification_question": "",
        "task_results": [],
        "execution_status": "none",
        "workflow_summary": None,
        "approval": None,
        "awaiting_approval": False,
        "approved": None,
        "rag_error": None,
        "mcp_error": None,
        "error": None,
    }
