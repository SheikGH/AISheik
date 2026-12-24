"""
LangGraph ToolNode subgraph for MCP catalog tools + ai-service-bound order tools.

What this file does:
  1) Connects to the existing mcp-server via app/services/mcp_client.py (no duplicate server/client)
  2) Optionally merges ownership-scoped order tools (get_my_orders / get_my_order_by_id)
  3) Wraps every ToolNode call with awrap_tool_call so our strict security boundaries stay active:
       - APPROVED_MCP_TOOLS + APPROVED_ORDER_TOOLS allowlist
       - Input validation (including reject customer_id/user_id on order tools)
       - Per-tool timeout + <tool_data> framing
  4) Runs a bounded StateGraph loop:
       START -> call_model --(tool_calls & under limit)--> ToolNode -> call_model
                           --(limit reached / empty)-----> finalize_after_limit -> END
                           --(final text answer)---------> END
"""

# Cell 1: imports and logger
import logging
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from app import config
from app.governance.prompt_versions import PROMPT_VERSION_MCP
from app.observability.ai_metrics import record_mcp_tool_durations, stage_timer
from app.observability.langsmith_setup import (
    attach_parent_callbacks,
    build_langchain_config,
)
from app.services.exceptions import OllamaServiceError
from app.services.mcp_chat_service import (
    MAX_CALLS_PER_ROUND,
    MCP_SHOPPING_ASSISTANT_SYSTEM_PROMPT,
    create_mcp_chat_model,
    invoke_chat_model,
    read_answer_text,
)
from app.services.mcp_groundedness import enforce_mcp_catalog_groundedness
from app.services.mcp_client import (
    execute_approved_tool,
    run_with_mcp_tools,
    select_bound_tools,
)
from app.auth.request_context import get_request_user_id
from app.services.order_tools import (
    build_order_tools,
    order_tool_user_id_is_consistent,
    principal_may_use_order_tools,
)

logger = logging.getLogger(__name__)

McpNextStep = Literal["tools", "finalize", "done"]


# Cell 2: isolated state for the MCP ToolNode subgraph
# Why a small dedicated state:
#   ToolNode expects a "messages" list of LangChain messages (AIMessage with tool_calls -> ToolMessage).
#   Keeping tool-calling scratch messages here keeps the parent ChatGraphState clean for users.
class McpSubgraphState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# Cell 3: pure routing helpers for the bounded tool-calling loop
def count_completed_tool_rounds(messages: list[BaseMessage]) -> int:
    # Step 1: count earlier AIMessages (before the latest message) that requested tool calls
    # Why exclude messages[-1]: messages[-1] is the turn currently being decided, not a completed round.
    if len(messages) <= 1:
        return 0
    return sum(
        1
        for message in messages[:-1]
        if isinstance(message, AIMessage) and bool(getattr(message, "tool_calls", None))
    )


def select_mcp_next_step(state: McpSubgraphState, max_rounds: int) -> McpNextStep:
    # Step 1: inspect the latest message emitted by call_model
    messages = state.get("messages") or []
    if not messages or not isinstance(messages[-1], AIMessage):
        return "finalize"

    last_message = messages[-1]
    tool_calls = getattr(last_message, "tool_calls", None) or []

    # Step 2: if the model asked for tools, allow execution only up to max_rounds
    if tool_calls:
        completed_rounds = count_completed_tool_rounds(messages)
        if completed_rounds < max_rounds:
            return "tools"
        return "finalize"

    # Step 3: if no tool calls and we have non-empty answer text, finish cleanly
    if read_answer_text(last_message):
        return "done"
    return "finalize"


# Cell 4: build a guarded LangGraph ToolNode reusing mcp_client.execute_approved_tool
# Why awrap_tool_call:
#   ToolNode invokes this async interceptor for EVERY tool call (including hallucinated tool names
#   not registered with ToolNode). That lets us keep 100% of mcp_client.py's allowlist, argument
#   validation, timeout, and <tool_data> prompt-injection framing inside LangGraph's ToolNode.
def build_guarded_tool_node(
    approved_tools: list[BaseTool],
    collected_results: list[dict[str, Any]],
) -> ToolNode:
    # Step 1: index approved tools by name for fast lookup
    tools_by_name = {tool.name: tool for tool in approved_tools}

    # Step 2: define the async interceptor passed into ToolNode
    async def guard_mcp_tool_call(request: Any, _handler: Any) -> ToolMessage:
        tool_call = request.tool_call
        tool_name = str(tool_call.get("name", ""))
        tool_args = tool_call.get("args", {})
        call_id = str(tool_call.get("id") or "call_0")

        # Execute strictly through mcp_client.execute_approved_tool (allowlist + validation + timeout + <tool_data>)
        outcome = await execute_approved_tool(tool_name, tool_args, tools_by_name)
        collected_results.append(
            {
                "tool": outcome["tool_name"],
                "ok": outcome["ok"],
                "content": outcome["content"],
                "raw_text": outcome["raw_text"],
                "duration_ms": outcome.get("duration_ms"),
                "outcome": outcome.get("outcome"),
            }
        )

        return ToolMessage(
            content=outcome["content"],
            tool_call_id=call_id,
            name=tool_name or "unknown_tool",
        )

    # Step 3: return a real LangGraph ToolNode configured with our security guard
    return ToolNode(approved_tools, awrap_tool_call=guard_mcp_tool_call)


# Cell 5: build and compile the bounded MCP ToolNode StateGraph
def build_mcp_tool_subgraph(
    model: Any,
    tools: list[BaseTool],
    collected_results: list[dict[str, Any]],
    model_run_config: dict | None = None,
    *,
    order_tools: list[BaseTool] | None = None,
):
    # Step 1: merge allowlisted catalog MCP tools + optional ownership-scoped order tools
    approved_tools = select_bound_tools(tools, order_tools)
    model_with_tools = model.bind_tools(approved_tools)
    max_rounds = max(1, config.MCP_MAX_TOOL_ROUNDS)

    # Step 2: Node A — ask the tool-bound model to select tools or answer directly
    async def call_model_node(state: McpSubgraphState) -> dict[str, Any]:
        ai_message = await invoke_chat_model(
            model_with_tools,
            state["messages"],
            run_config=model_run_config,
        )
        tool_calls = getattr(ai_message, "tool_calls", None) or []
        if len(tool_calls) > MAX_CALLS_PER_ROUND:
            ai_message = ai_message.model_copy(
                update={"tool_calls": list(tool_calls[:MAX_CALLS_PER_ROUND])}
            )
        return {"messages": [ai_message]}

    # Step 3: Node B — real LangGraph ToolNode executing guarded MCP tools
    tool_node = build_guarded_tool_node(approved_tools, collected_results)

    # Step 4: Node C — fallback synthesis when max tool rounds are reached (no tools bound)
    async def finalize_after_limit_node(state: McpSubgraphState) -> dict[str, Any]:
        messages = list(state["messages"])
        # Drop an unresolved trailing tool-call AIMessage so Ollama sees valid message history
        if messages and isinstance(messages[-1], AIMessage) and getattr(messages[-1], "tool_calls", None):
            messages = messages[:-1]
        messages.append(
            HumanMessage(
                content=(
                    "Please write a clear, concise final answer for the customer "
                    "using only the tool results already provided."
                )
            )
        )
        final_message = await invoke_chat_model(
            model,
            messages,
            run_config=model_run_config,
        )
        return {"messages": [final_message]}

    # Step 5: conditional edge selector bound to max_rounds
    def route_after_model(state: McpSubgraphState) -> McpNextStep:
        return select_mcp_next_step(state, max_rounds)

    # Step 6: assemble the StateGraph
    builder = StateGraph(McpSubgraphState)
    builder.add_node("call_model", call_model_node)
    builder.add_node("tools", tool_node)
    builder.add_node("finalize_after_limit", finalize_after_limit_node)

    builder.add_edge(START, "call_model")
    builder.add_conditional_edges(
        "call_model",
        route_after_model,
        {
            "tools": "tools",
            "finalize": "finalize_after_limit",
            "done": END,
        },
    )
    builder.add_edge("tools", "call_model")
    builder.add_edge("finalize_after_limit", END)

    return builder.compile()


# Cell 6: run the MCP ToolNode subgraph (unit-testable with fake model and fake tools)
async def run_mcp_tool_subgraph(
    model: Any,
    tools: list[BaseTool],
    history: list[BaseMessage],
    question: str,
    *,
    conversation_id: str | None = None,
    parent_config: dict | None = None,
    order_tools: list[BaseTool] | None = None,
) -> dict[str, Any]:
    # Step 1: build nested run configs (subgraph root + model child spans)
    subgraph_config = build_langchain_config(
        run_name="langgraph_mcp_subgraph",
        conversation_id=conversation_id,
        route="mcp",
        tags=["langgraph", "mcp", "subgraph"],
        extra_metadata={
            "prompt_version": PROMPT_VERSION_MCP,
            "prompt_role": "mcp",
        },
    )
    subgraph_config = attach_parent_callbacks(subgraph_config, parent_config)
    model_run_config = build_langchain_config(
        run_name="langchain_mcp_tool_model",
        conversation_id=conversation_id,
        route="mcp",
        tags=["langchain", "mcp", "tool-model"],
        extra_metadata={
            "prompt_version": PROMPT_VERSION_MCP,
            "prompt_role": "mcp",
        },
    )
    model_run_config = attach_parent_callbacks(model_run_config, subgraph_config)

    # Step 2: prepare a fresh results collector and compile the ToolNode subgraph
    collected_results: list[dict[str, Any]] = []
    subgraph = build_mcp_tool_subgraph(
        model,
        tools,
        collected_results,
        model_run_config=model_run_config,
        order_tools=order_tools,
    )

    # Step 3: assemble initial messages: MCP system rules + conversation history + question
    initial_messages: list[BaseMessage] = [
        SystemMessage(content=MCP_SHOPPING_ASSISTANT_SYSTEM_PROMPT),
        *history,
        HumanMessage(content=question),
    ]

    # Step 4: run the compiled LangGraph ToolNode subgraph under the nested config
    with stage_timer("mcp_session"):
        final_state = await subgraph.ainvoke({"messages": initial_messages}, config=subgraph_config)
    final_messages = final_state.get("messages") or []
    last_message = final_messages[-1] if final_messages else None
    answer = read_answer_text(last_message) if isinstance(last_message, AIMessage) else ""

    # Step 5: reject empty answers cleanly
    if not answer:
        raise OllamaServiceError("Empty response from the model")

    # Step 6: collect names of tools that succeeded + record tool timings once
    tools_used = [item["tool"] for item in collected_results if item.get("ok")]
    record_mcp_tool_durations(collected_results)

    # Step 7: Phase 8 Unit 2B — conservative catalog groundedness (no invented product facts)
    grounded_answer = enforce_mcp_catalog_groundedness(
        question,
        answer,
        tools_used=tools_used,
        mcp_results=collected_results,
    )
    logger.info(
        "MCP ToolNode subgraph complete | tools_used=%s | grounded=%s",
        tools_used,
        grounded_answer != answer,
    )

    return {
        "answer": grounded_answer,
        "tools_used": tools_used,
        "mcp_results": collected_results,
    }


# Cell 7: full live MCP + LangGraph ToolNode entrypoint
# Example output: {"answer": "We have 1 Laptop in stock for $2,500.", "tools_used": ["search_products"], "mcp_results": [...]}
async def ask_mcp_via_graph(
    history: list[BaseMessage],
    question: str,
    *,
    conversation_id: str | None = None,
    parent_config: dict | None = None,
    authorization: str | None = None,
    user_id: str | None = None,
    roles: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    # Step 1: open a live MCP stdio session via existing mcp_client.py, discover tools, and run the subgraph
    async def run_session(tools: list[BaseTool]) -> dict[str, Any]:
        model = create_mcp_chat_model()
        # Order tools are ai-service-bound (User role only); never discovered from anonymous MCP.
        order_tools: list[BaseTool] = []
        resolved_user_id = (user_id or get_request_user_id() or "").strip()
        if (
            authorization
            and resolved_user_id
            and principal_may_use_order_tools(tuple(roles or ()))
            and order_tool_user_id_is_consistent(resolved_user_id)
        ):
            order_tools = build_order_tools(
                authorization=authorization,
                user_id=resolved_user_id,
            )

        return await run_mcp_tool_subgraph(
            model,
            tools,
            history,
            question,
            conversation_id=conversation_id,
            parent_config=parent_config,
            order_tools=order_tools,
        )

    return await run_with_mcp_tools(run_session)
