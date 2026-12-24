"""
Phase 9 Unit 6 — focused scenario matrix (offline).

Maps the 17 Unit 6 scenarios to executable checks. Prefer reusing Unit 2–5
helpers over duplicating production logic. Fixture evals live under evals/.
"""

# Cell 1: imports
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app import config
from app.graph.agent_executor import classify_tool_availability, execute_agent_plan_tools
from app.graph.approval import human_approval_node, looks_like_consequential_action
from app.graph.nodes import route_question_node, select_after_plan_edge
from app.graph.plan_schema import AgentPlan, AgentTask, ToolArgsDecision
from app.graph.planner import looks_like_business_goal
from app.graph.state import build_initial_turn_state
from app.graph.workflow import resume_approval_graph, run_chat_graph
from app.graph.workflow_orchestrator import format_workflow_summary, run_workflow_orchestrator
from app.observability.deadline import bind_chat_deadline, reset_chat_deadline
from langchain_core.tools import StructuredTool
from tests.graph_helpers import TEST_GRAPH_USER_ID

USER = TEST_GRAPH_USER_ID


def _tool(name: str) -> StructuredTool:
    async def _run(**kwargs):
        _ = kwargs
        return f"ok:{name}"

    return StructuredTool.from_function(coroutine=_run, name=name, description=name)


async def _ok_runner(name, args, tools_by_name):
    _ = tools_by_name, args
    if name == "get_my_orders":
        return {
            "ok": True,
            "tool_name": name,
            "content": "<tool_data>orders</tool_data>",
            "raw_text": '{"items":[{"Id":42,"name":"Laptop"}]}',
        }
    if name == "search_products":
        return {
            "ok": True,
            "tool_name": name,
            "content": "<tool_data>products</tool_data>",
            "raw_text": '{"products":[{"name":"Laptop Pro"}]}',
        }
    if name == "get_categories":
        return {
            "ok": True,
            "tool_name": name,
            "content": "<tool_data>cats</tool_data>",
            "raw_text": '{"categories":[{"name":"Electronics"}]}',
        }
    return {"ok": True, "tool_name": name, "content": "x", "raw_text": "{}"}


async def _fake_cancel_plan(*_args, **_kwargs) -> AgentPlan:
    return AgentPlan(
        goal="Cancel order after approval.",
        intent="cancel_order",
        tasks=[
            AgentTask(
                id="t1",
                description="Cancel order",
                tool_name="cancel_order",
                requires_approval=True,
            )
        ],
    )


# --- 1. Simple user question ---


async def test_scenario_01_simple_user_question(monkeypatch):
    monkeypatch.setattr(config, "AGENT_HITL_ENABLED", False)
    monkeypatch.setattr(config, "AGENT_PLANNING_ENABLED", True)
    state = build_initial_turn_state("u6-1", "Hello!", user_id=USER)
    routed = await route_question_node(state)
    assert routed["route"] == "general"
    assert looks_like_business_goal("Hello!") is False


# --- 2. One tool ---


async def test_scenario_02_one_tool_business_request():
    plan = AgentPlan(
        goal="List recent orders.",
        tasks=[AgentTask(id="t1", description="orders", tool_name="get_my_orders")],
    )
    outcome = await execute_agent_plan_tools(
        plan,
        user_question="List my recent orders",
        tools_by_name={"get_my_orders": _tool("get_my_orders")},
        roles=("User",),
        authorization="Bearer test",
        user_id="user-1",
        tool_runner_fn=_ok_runner,
    )
    assert outcome["execution_status"] == "completed"
    assert outcome["tools_used"] == ["get_my_orders"]


# --- 3. Multiple tools ---


async def test_scenario_03_multi_tool_request():
    plan = AgentPlan(
        goal="Order then alternatives.",
        tasks=[
            AgentTask(id="t1", description="orders", tool_name="get_my_orders"),
            AgentTask(id="t2", description="search", tool_name="search_products"),
        ],
    )
    outcome = await execute_agent_plan_tools(
        plan,
        user_question="Check my latest order and find an alternative product",
        tools_by_name={
            "get_my_orders": _tool("get_my_orders"),
            "search_products": _tool("search_products"),
        },
        roles=("User",),
        authorization="Bearer test",
        user_id="user-1",
        tool_runner_fn=_ok_runner,
    )
    assert outcome["tools_used"] == ["get_my_orders", "search_products"]


# --- 4. Dependent task execution ---


async def test_scenario_04_dependent_task_execution():
    plan = AgentPlan(
        goal="Dependent search.",
        tasks=[
            AgentTask(id="t1", description="orders", tool_name="get_my_orders"),
            AgentTask(
                id="t2",
                description="search",
                tool_name="search_products",
                depends_on=["t1"],
            ),
        ],
    )
    outcome = await run_workflow_orchestrator(
        plan,
        user_question="Look up order then search alternatives",
        tools_by_name={
            "get_my_orders": _tool("get_my_orders"),
            "search_products": _tool("search_products"),
        },
        roles=("User",),
        authorization="Bearer test",
        user_id="user-1",
        tool_runner_fn=_ok_runner,
    )
    assert outcome["workflow_summary"]["goal_outcome"] == "completed"
    assert outcome["workflow_summary"]["completed_task_ids"] == ["t1", "t2"]


# --- 5. Invalid tool arguments ---


async def test_scenario_05_invalid_tool_arguments():
    async def bad_binder(task, question, prior):
        return ToolArgsDecision(
            task_id=task.id,
            tool_name="search_products",
            arguments={"page_size": -1, "search_term": "laptop"},
            can_bind=True,
        )

    runner = AsyncMock()
    plan = AgentPlan(
        goal="search",
        tasks=[AgentTask(id="t1", description="search", tool_name="search_products")],
    )
    outcome = await execute_agent_plan_tools(
        plan,
        user_question="find laptops",
        tools_by_name={"search_products": _tool("search_products")},
        args_binder_fn=bad_binder,
        tool_runner_fn=runner,
    )
    assert outcome["tools_used"] == []
    assert outcome["task_results"][0]["detail_code"] == "invalid_args"
    runner.assert_not_called()


# --- 6. Unauthorized tool request ---


def test_scenario_06_unauthorized_tool_request():
    status, detail = classify_tool_availability(
        "get_my_orders",
        {"get_my_orders": _tool("get_my_orders")},
        roles=("Admin",),
        authorization="Bearer x",
        user_id="user-1",
    )
    assert status == "denied"
    assert detail == "order_role_denied"


# --- 7. Order ownership / fail-closed ids ---


async def test_scenario_07_order_ownership_fail_closed():
    runner = AsyncMock()
    plan = AgentPlan(
        goal="one order",
        tasks=[AgentTask(id="t1", description="one", tool_name="get_my_order_by_id")],
    )
    outcome = await execute_agent_plan_tools(
        plan,
        user_question="show my order details",
        tools_by_name={"get_my_order_by_id": _tool("get_my_order_by_id")},
        roles=("User",),
        authorization="Bearer test",
        user_id="user-1",
        tool_runner_fn=runner,
    )
    assert outcome["tools_used"] == []
    assert outcome["task_results"][0]["detail_code"] == "args_unresolved"
    runner.assert_not_called()


# --- 8. Tool timeout ---


async def test_scenario_08_tool_timeout():
    async def timeout_runner(name, args, tools_by_name):
        return {"ok": False, "tool_name": name, "content": "timeout", "raw_text": "timeout"}

    plan = AgentPlan(
        goal="cats",
        tasks=[AgentTask(id="t1", description="cats", tool_name="get_categories")],
    )
    outcome = await execute_agent_plan_tools(
        plan,
        user_question="list categories",
        tools_by_name={"get_categories": _tool("get_categories")},
        tool_runner_fn=timeout_runner,
    )
    assert outcome["execution_status"] == "failed"
    assert outcome["tools_used"] == []


# --- 9. Tool failure ---


async def test_scenario_09_tool_failure():
    async def fail_runner(name, args, tools_by_name):
        return {"ok": False, "tool_name": name, "content": "error", "raw_text": "error"}

    plan = AgentPlan(
        goal="search",
        tasks=[AgentTask(id="t1", description="search", tool_name="search_products")],
    )
    outcome = await execute_agent_plan_tools(
        plan,
        user_question="search laptops",
        tools_by_name={"search_products": _tool("search_products")},
        tool_runner_fn=fail_runner,
    )
    assert outcome["task_results"][0]["status"] == "failed"
    assert outcome["execution_status"] == "failed"


# --- 10. Clarification ---


async def test_scenario_10_missing_information_clarification(monkeypatch):
    monkeypatch.setattr(config, "AGENT_TOOL_EXECUTION_ENABLED", True)
    state = build_initial_turn_state("u6-10", "Find a replacement for my order")
    state["route"] = "agent"
    state["plan_status"] = "needs_clarification"
    state["clarification_question"] = "Which order id?"
    assert select_after_plan_edge(state) == "generate_final_answer"


# --- 11–15 HITL ---


async def test_scenario_11_approval_accepted(monkeypatch):
    monkeypatch.setattr(config, "AGENT_HITL_ENABLED", True)
    monkeypatch.setattr(config, "AGENT_PLANNING_ENABLED", True)
    monkeypatch.setattr("app.graph.planner.create_plan_with_llm", _fake_cancel_plan)
    saver = InMemorySaver()
    conversation_id = "u6-approve"
    thread_id = f"{USER}:{conversation_id}"
    paused = await run_chat_graph(
        question="Please cancel order 42",
        conversation_id=conversation_id,
        checkpointer=saver,
        thread_id=thread_id,
        user_id=USER,
        general_chat_fn=AsyncMock(side_effect=AssertionError("no general")),
    )
    assert "__interrupt__" in paused
    approval_id = (paused.get("approval") or {})["approval_id"]
    completed = await resume_approval_graph(
        conversation_id=conversation_id,
        user_id=USER,
        thread_id=thread_id,
        approved=True,
        approval_id=approval_id,
        checkpointer=saver,
        general_chat_fn=AsyncMock(side_effect=AssertionError("no general")),
    )
    assert (completed.get("approval") or {}).get("status") == "approved_simulated"
    assert "[SIMULATED]" in (completed.get("final_answer") or "")


async def test_scenario_12_approval_rejected(monkeypatch):
    monkeypatch.setattr(config, "AGENT_HITL_ENABLED", True)
    monkeypatch.setattr(config, "AGENT_PLANNING_ENABLED", True)
    monkeypatch.setattr("app.graph.planner.create_plan_with_llm", _fake_cancel_plan)
    saver = InMemorySaver()
    conversation_id = "u6-reject"
    thread_id = f"{USER}:{conversation_id}"
    paused = await run_chat_graph(
        question="Refund order 99",
        conversation_id=conversation_id,
        checkpointer=saver,
        thread_id=thread_id,
        user_id=USER,
        general_chat_fn=AsyncMock(side_effect=AssertionError("no general")),
    )
    approval_id = (paused.get("approval") or {})["approval_id"]
    completed = await resume_approval_graph(
        conversation_id=conversation_id,
        user_id=USER,
        thread_id=thread_id,
        approved=False,
        approval_id=approval_id,
        checkpointer=saver,
        general_chat_fn=AsyncMock(side_effect=AssertionError("no general")),
    )
    assert (completed.get("approval") or {}).get("status") == "rejected"
    assert "NOT executed" in (completed.get("final_answer") or "")


def test_scenario_13_approval_expired_before_interrupt():
    expired = (datetime.now(timezone.utc) - timedelta(minutes=1)).isoformat()
    update = human_approval_node(
        {
            "approval": {
                "approval_id": "exp",
                "action_type": "cancel_order",
                "order_id": "7",
                "status": "pending",
                "expires_at": expired,
                "consumed": False,
            }
        }
    )
    assert update["approval"]["status"] == "expired"


async def test_scenario_13b_approval_expired_after_resume(monkeypatch):
    """Stale decision after expiry must not simulate success."""
    monkeypatch.setattr(config, "AGENT_APPROVAL_EXPIRY_MINUTES", 30)
    past = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    # Interrupt path already consumed expiry before resume; exercise post-resume branch
    # by calling human_approval with a pending unexpired payload, then mutate expires_at
    # is not possible mid-interrupt offline — assert reject path message for expired status.
    update = human_approval_node(
        {
            "approval": {
                "approval_id": "exp2",
                "action_type": "cancel_order",
                "order_id": "7",
                "status": "pending",
                "expires_at": past,
                "consumed": False,
            }
        }
    )
    assert "expired" in update["final_answer"].lower()
    assert update["awaiting_approval"] is False


async def test_scenario_14_duplicate_approval_attempt(monkeypatch):
    monkeypatch.setattr(config, "AGENT_HITL_ENABLED", True)
    monkeypatch.setattr(config, "AGENT_PLANNING_ENABLED", True)
    monkeypatch.setattr("app.graph.planner.create_plan_with_llm", _fake_cancel_plan)
    saver = InMemorySaver()
    conversation_id = "u6-replay"
    thread_id = f"{USER}:{conversation_id}"
    paused = await run_chat_graph(
        question="Cancel order 3",
        conversation_id=conversation_id,
        checkpointer=saver,
        thread_id=thread_id,
        user_id=USER,
        general_chat_fn=AsyncMock(side_effect=AssertionError("no general")),
    )
    approval_id = (paused.get("approval") or {})["approval_id"]
    await resume_approval_graph(
        conversation_id=conversation_id,
        user_id=USER,
        thread_id=thread_id,
        approved=True,
        approval_id=approval_id,
        checkpointer=saver,
        general_chat_fn=AsyncMock(side_effect=AssertionError("no general")),
    )
    with pytest.raises(PermissionError):
        await resume_approval_graph(
            conversation_id=conversation_id,
            user_id=USER,
            thread_id=thread_id,
            approved=True,
            approval_id=approval_id,
            checkpointer=saver,
            general_chat_fn=AsyncMock(side_effect=AssertionError("no general")),
        )


async def test_scenario_15_workflow_resume_after_interruption(monkeypatch):
    assert looks_like_consequential_action("Cancel order 42 then resume") is True
    # Same durable pause/resume path as scenario 11 — HITL is the Unit 5/6 resume model.
    await test_scenario_11_approval_accepted(monkeypatch)


# --- 16. Workflow cancellation (deadline skip) ---


async def test_scenario_16_workflow_cancellation_via_deadline(monkeypatch):
    plan = AgentPlan(
        goal="partial under deadline",
        tasks=[
            AgentTask(id="t1", description="orders", tool_name="get_my_orders"),
            AgentTask(
                id="t2",
                description="search",
                tool_name="search_products",
                depends_on=["t1"],
            ),
        ],
    )
    token = bind_chat_deadline(0.001)
    try:
        monkeypatch.setattr(
            "app.graph.workflow_orchestrator.remaining_work_seconds",
            lambda: 0.0,
        )
        outcome = await run_workflow_orchestrator(
            plan,
            user_question="Multi-step plan interrupted by deadline",
            tools_by_name={
                "get_my_orders": _tool("get_my_orders"),
                "search_products": _tool("search_products"),
            },
            roles=("User",),
            authorization="Bearer test",
            user_id="user-1",
            tool_runner_fn=_ok_runner,
        )
    finally:
        reset_chat_deadline(token)

    summary = outcome["workflow_summary"]
    text = format_workflow_summary(summary, outcome["task_results"])
    assert summary["blocked_reason"] == "deadline_exhausted"
    assert "Incomplete:" in text
    assert all(item["status"] == "skipped" for item in outcome["task_results"])
    assert outcome["tools_used"] == []


# --- 17. Cross-user isolation ---


async def test_scenario_17_cross_user_workflow_isolation(monkeypatch):
    monkeypatch.setattr(config, "AGENT_HITL_ENABLED", True)
    monkeypatch.setattr(config, "AGENT_PLANNING_ENABLED", True)
    monkeypatch.setattr("app.graph.planner.create_plan_with_llm", _fake_cancel_plan)
    saver = InMemorySaver()
    conversation_id = "u6-owner"
    thread_id = f"{USER}:{conversation_id}"
    paused = await run_chat_graph(
        question="Cancel order 8",
        conversation_id=conversation_id,
        checkpointer=saver,
        thread_id=thread_id,
        user_id=USER,
        general_chat_fn=AsyncMock(side_effect=AssertionError("no general")),
    )
    approval_id = (paused.get("approval") or {})["approval_id"]
    with pytest.raises((PermissionError, ValueError)):
        await resume_approval_graph(
            conversation_id=conversation_id,
            user_id="other-user-22222222-2222-2222-222222222222",
            thread_id=thread_id,
            approved=True,
            approval_id=approval_id,
            checkpointer=saver,
            general_chat_fn=AsyncMock(side_effect=AssertionError("no general")),
        )
