"""
Phase 9 Unit 3 — plan-constrained tool selection and execution (offline).

Covers the approved assessment scenarios without live Ollama/MCP.
"""

# Cell 1: imports
from unittest.mock import AsyncMock

from langchain_core.tools import StructuredTool

from app import config
from app.graph import agent_executor as agent_executor_mod
from app.graph.agent_executor import (
    classify_tool_availability,
    execute_agent_plan_tools,
    execute_agent_tools_node,
    format_execution_summary,
    plan_order_respects_dependencies,
)
from app.graph.nodes import generate_final_answer_node, select_after_plan_edge
from app.graph.plan_schema import AgentPlan, AgentTask, ToolArgsDecision
from app.graph.state import build_initial_turn_state
from tests.graph_helpers import run_owned_chat_graph as run_chat_graph


def _tool(name: str) -> StructuredTool:
    async def _run(**kwargs):
        _ = kwargs
        return f"ok:{name}"

    return StructuredTool.from_function(
        coroutine=_run,
        name=name,
        description=name,
    )


def _sample_plan() -> AgentPlan:
    return AgentPlan(
        goal="Check latest order and find an alternative product.",
        intent="order_lookup_and_alternatives",
        tasks=[
            AgentTask(id="t1", description="List my orders", tool_name="get_my_orders"),
            AgentTask(
                id="t2",
                description="Search alternatives",
                tool_name="search_products",
                depends_on=["t1"],
            ),
            AgentTask(
                id="t3",
                description="Present options",
                tool_name=None,
                depends_on=["t2"],
            ),
        ],
    )


# Cell 2: selection / ordering helpers


def test_plan_order_respects_dependencies():
    ok = AgentPlan(
        goal="g",
        tasks=[
            AgentTask(id="t1", description="a", tool_name=None),
            AgentTask(id="t2", description="b", tool_name=None, depends_on=["t1"]),
        ],
    )
    bad = AgentPlan(
        goal="g",
        tasks=[
            AgentTask(id="t2", description="b", tool_name=None, depends_on=["t1"]),
            AgentTask(id="t1", description="a", tool_name=None),
        ],
    )
    assert plan_order_respects_dependencies(ok.tasks) is True
    assert plan_order_respects_dependencies(bad.tasks) is False


def test_unknown_tool_is_denied():
    status, detail = classify_tool_availability(
        "cancel_order",
        {"search_products": _tool("search_products")},
        roles=("User",),
        authorization="Bearer x",
        user_id="user-1",
    )
    assert status == "denied"
    assert detail == "not_allowlisted"


def test_order_tool_unauthorized_without_user_role():
    status, detail = classify_tool_availability(
        "get_my_orders",
        {"get_my_orders": _tool("get_my_orders")},
        roles=("Admin",),
        authorization="Bearer x",
        user_id="user-1",
    )
    assert status == "denied"
    assert detail == "order_role_denied"


# Cell 3: execution scenarios


async def test_valid_plan_successful_mock_execution():
    tools = {
        "get_my_orders": _tool("get_my_orders"),
        "search_products": _tool("search_products"),
    }

    async def runner(name, args, tools_by_name):
        assert name in tools_by_name
        if name == "get_my_orders":
            return {
                "ok": True,
                "tool_name": name,
                "content": "<tool_data>orders</tool_data>",
                "raw_text": '{"items":[{"Id":42}]}',
            }
        return {
            "ok": True,
            "tool_name": name,
            "content": "<tool_data>products</tool_data>",
            "raw_text": '{"products":[{"name":"Laptop"}]}',
        }

    outcome = await execute_agent_plan_tools(
        _sample_plan(),
        user_question="Check my latest order and find an alternative product",
        tools_by_name=tools,
        roles=("User",),
        authorization="Bearer test",
        user_id="user-1",
        tool_runner_fn=runner,
    )
    assert outcome["execution_status"] == "completed"
    assert outcome["tools_used"] == ["get_my_orders", "search_products"]
    statuses = {item["task_id"]: item["status"] for item in outcome["task_results"]}
    assert statuses["t1"] == "succeeded"
    assert statuses["t2"] == "succeeded"
    assert statuses["t3"] == "succeeded"
    assert outcome["task_results"][2]["detail_code"] == "no_tool"


async def test_invalid_arguments_fail_without_success_claim():
    tools = {"search_products": _tool("search_products")}
    runner = AsyncMock(return_value={"ok": True, "raw_text": "x", "content": "x"})

    async def bad_binder(task, question, prior):
        return ToolArgsDecision(
            task_id=task.id,
            tool_name="search_products",
            arguments={"page_size": -1, "search_term": "laptop"},
            can_bind=True,
        )

    plan = AgentPlan(
        goal="search",
        tasks=[AgentTask(id="t1", description="search", tool_name="search_products")],
    )
    outcome = await execute_agent_plan_tools(
        plan,
        user_question="find laptops",
        tools_by_name=tools,
        args_binder_fn=bad_binder,
        tool_runner_fn=runner,
    )
    assert outcome["tools_used"] == []
    assert outcome["task_results"][0]["status"] == "failed"
    assert outcome["task_results"][0]["detail_code"] == "invalid_args"
    runner.assert_not_called()


async def test_ownership_forbidden_identity_args_rejected():
    runner = AsyncMock()

    # Do not invent order ids: without an order id in the question / prior results, fail closed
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
    assert outcome["task_results"][0]["status"] == "failed"
    assert outcome["task_results"][0]["detail_code"] == "args_unresolved"
    runner.assert_not_called()

    # customer_id spoof keys are stripped; unexpected non-identity keys still fail validation
    async def spoof_binder(task, question, prior):
        return ToolArgsDecision(
            task_id=task.id,
            tool_name="get_my_orders",
            arguments={"page": 1, "page_size": 10, "owned_by": "other-user"},
            can_bind=True,
        )

    outcome2 = await execute_agent_plan_tools(
        AgentPlan(
            goal="orders",
            tasks=[AgentTask(id="t1", description="orders", tool_name="get_my_orders")],
        ),
        user_question="list my orders",
        tools_by_name={"get_my_orders": _tool("get_my_orders")},
        roles=("User",),
        authorization="Bearer test",
        user_id="user-1",
        args_binder_fn=spoof_binder,
        tool_runner_fn=runner,
    )
    assert outcome2["tools_used"] == []
    assert outcome2["task_results"][0]["status"] == "failed"
    assert outcome2["task_results"][0]["detail_code"] == "invalid_args"
    runner.assert_not_called()


async def test_timeout_and_execution_errors_are_failed():
    tools = {"get_categories": _tool("get_categories")}

    async def timeout_runner(name, args, tools_by_name):
        return {"ok": False, "tool_name": name, "content": "timeout", "raw_text": "timeout"}

    plan = AgentPlan(
        goal="cats",
        tasks=[AgentTask(id="t1", description="cats", tool_name="get_categories")],
    )
    outcome = await execute_agent_plan_tools(
        plan,
        user_question="list categories as a plan step",
        tools_by_name=tools,
        tool_runner_fn=timeout_runner,
    )
    assert outcome["tools_used"] == []
    assert outcome["task_results"][0]["status"] == "failed"
    assert outcome["execution_status"] == "failed"


async def test_empty_results_not_marked_succeeded():
    tools = {"get_categories": _tool("get_categories")}

    async def empty_runner(name, args, tools_by_name):
        return {"ok": False, "tool_name": name, "content": "empty", "raw_text": ""}

    plan = AgentPlan(
        goal="cats",
        tasks=[AgentTask(id="t1", description="cats", tool_name="get_categories")],
    )
    outcome = await execute_agent_plan_tools(
        plan,
        user_question="categories",
        tools_by_name=tools,
        tool_runner_fn=empty_runner,
    )
    assert "get_categories" not in outcome["tools_used"]
    assert outcome["task_results"][0]["status"] == "failed"


async def test_tasks_without_tools_are_succeeded_no_tool():
    plan = AgentPlan(
        goal="present",
        tasks=[AgentTask(id="t1", description="Present only", tool_name=None)],
    )
    runner = AsyncMock()
    outcome = await execute_agent_plan_tools(
        plan,
        user_question="present",
        tools_by_name={},
        tool_runner_fn=runner,
    )
    assert outcome["task_results"][0]["status"] == "succeeded"
    assert outcome["task_results"][0]["detail_code"] == "no_tool"
    assert outcome["tools_used"] == []
    runner.assert_not_called()


async def test_prerequisite_failure_skips_dependents():
    tools = {"search_products": _tool("search_products")}

    async def fail_first(name, args, tools_by_name):
        return {"ok": False, "tool_name": name, "content": "err", "raw_text": "err"}

    plan = AgentPlan(
        goal="g",
        tasks=[
            AgentTask(id="t1", description="search", tool_name="search_products"),
            AgentTask(
                id="t2",
                description="categories",
                tool_name="get_categories",
                depends_on=["t1"],
            ),
        ],
    )
    outcome = await execute_agent_plan_tools(
        plan,
        user_question="find products then categories",
        tools_by_name={**tools, "get_categories": _tool("get_categories")},
        tool_runner_fn=fail_first,
    )
    assert outcome["task_results"][0]["status"] == "failed"
    assert outcome["task_results"][1]["status"] == "skipped"
    assert outcome["task_results"][1]["detail_code"] == "prerequisite_not_succeeded"


async def test_out_of_list_order_deps_still_execute_via_ready_queue():
    # Unit 4: valid DAG with deps listed before their prerequisites still runs
    calls: list[str] = []

    async def runner(name, args, tools_by_name):
        calls.append(name)
        return {
            "ok": True,
            "tool_name": name,
            "content": "<tool_data>ok</tool_data>",
            "raw_text": "{}",
        }

    plan = AgentPlan(
        goal="g",
        tasks=[
            AgentTask(id="t2", description="b", tool_name="get_categories", depends_on=["t1"]),
            AgentTask(id="t1", description="a", tool_name="get_categories"),
        ],
    )
    outcome = await execute_agent_plan_tools(
        plan,
        user_question="x",
        tools_by_name={"get_categories": _tool("get_categories")},
        tool_runner_fn=runner,
    )
    assert outcome["execution_status"] == "completed"
    # t1 runs once; t2 reuses identical get_categories args
    assert calls == ["get_categories"]
    assert outcome["task_results"][0]["task_id"] == "t1"
    assert outcome["task_results"][1]["detail_code"] == "reused_prior_result"


async def test_clarification_plan_skips_executor_edge(monkeypatch):
    monkeypatch.setattr(config, "AGENT_TOOL_EXECUTION_ENABLED", True)
    state = build_initial_turn_state("c1", "Find a replacement for my order")
    state["route"] = "agent"
    state["plan_status"] = "needs_clarification"
    state["clarification_question"] = "Which order id?"
    assert select_after_plan_edge(state) == "generate_final_answer"


async def test_invalid_plan_does_not_invoke_executor(monkeypatch):
    monkeypatch.setattr(config, "AGENT_TOOL_EXECUTION_ENABLED", True)
    state = {
        "plan_status": "invalid",
        "agent_plan": None,
        "user_question": "x",
    }
    assert select_after_plan_edge(state) == "generate_final_answer"
    update = await execute_agent_tools_node(state, tool_runner_fn=AsyncMock())
    assert update["execution_status"] == "skipped"
    assert update.get("tools_used", []) == []


async def test_feature_flag_default_preserves_plan_only(monkeypatch):
    monkeypatch.setattr(config, "AGENT_TOOL_EXECUTION_ENABLED", False)
    state = build_initial_turn_state("c1", "Check my latest order and find an alternative")
    state["route"] = "agent"
    state["plan_status"] = "valid"
    state["agent_plan"] = _sample_plan().model_dump()
    assert select_after_plan_edge(state) == "generate_final_answer"
    final = await generate_final_answer_node(state)
    assert "No tools were executed yet" in final["final_answer"]


async def test_honest_success_failure_reporting():
    summary = format_execution_summary(
        _sample_plan(),
        [
            {
                "task_id": "t1",
                "tool_name": "get_my_orders",
                "status": "succeeded",
                "detail_code": "success",
                "output_preview": '{"items":[]}',
            },
            {
                "task_id": "t2",
                "tool_name": "search_products",
                "status": "failed",
                "detail_code": "tool_failed",
                "output_preview": "",
            },
        ],
        execution_status="partial",
    )
    assert "status=succeeded" in summary
    assert "status=failed" in summary
    assert "partial" in summary
    assert "cancelled" not in summary.lower()


async def test_execute_node_with_injected_tools(monkeypatch):
    monkeypatch.setattr(config, "AGENT_TOOL_EXECUTION_ENABLED", True)
    monkeypatch.setattr(config, "AGENT_PLANNING_ENABLED", True)

    async def runner(name, args, tools_by_name):
        return {
            "ok": True,
            "tool_name": name,
            "content": f"<tool_data>{name}</tool_data>",
            "raw_text": '{"ok":true}',
        }

    state = build_initial_turn_state(
        "c-exec",
        "Check my latest order and find an alternative product",
        user_id="user-1",
    )
    state["route"] = "agent"
    state["plan_status"] = "valid"
    state["agent_plan"] = _sample_plan().model_dump()
    state["user_question"] = "Check my latest order and find an alternative product"

    tools = {
        "get_my_orders": _tool("get_my_orders"),
        "search_products": _tool("search_products"),
    }
    update = await execute_agent_tools_node(
        state,
        tool_runner_fn=runner,
        tools_by_name=tools,
        authorization="Bearer test",
        roles=("User",),
    )
    assert update["execution_status"] == "completed"
    assert update["tools_used"] == ["get_my_orders", "search_products"]


async def test_ordinary_mcp_question_does_not_use_agent_executor(monkeypatch):
    monkeypatch.setattr(config, "AGENT_TOOL_EXECUTION_ENABLED", True)
    monkeypatch.setattr(config, "AGENT_PLANNING_ENABLED", True)
    planned = AsyncMock(side_effect=AssertionError("planner must not run"))
    executed = AsyncMock(side_effect=AssertionError("agent executor must not run"))
    monkeypatch.setattr("app.graph.planner.create_plan_with_llm", planned)
    monkeypatch.setattr("app.graph.nodes.run_execute_agent_tools_node", executed)

    fake_mcp = AsyncMock(
        return_value={
            "answer": "Catalog answer",
            "tools_used": ["search_products"],
            "mcp_results": [{"tool": "search_products"}],
        }
    )
    monkeypatch.setattr("app.graph.nodes.ask_mcp_via_graph", fake_mcp)
    monkeypatch.setattr(config, "MCP_ENABLED", True)

    result = await run_chat_graph(
        "What laptops are available?",
        "conv-u3-mcp",
        general_chat_fn=AsyncMock(return_value="unused"),
    )
    assert result["route"] == "mcp"
    planned.assert_not_called()
    executed.assert_not_called()
    fake_mcp.assert_awaited()


async def test_full_graph_execution_when_flag_enabled(monkeypatch):
    monkeypatch.setattr(config, "AGENT_TOOL_EXECUTION_ENABLED", True)
    monkeypatch.setattr(config, "AGENT_PLANNING_ENABLED", True)

    async def fake_plan(question: str, *, conversation_id: str | None = None):
        _ = question, conversation_id
        return _sample_plan()

    async def runner(name, args, tools_by_name):
        return {
            "ok": True,
            "tool_name": name,
            "content": f"<tool_data>{name}</tool_data>",
            "raw_text": '{"items":[{"Id":7}]}' if name == "get_my_orders" else '{"products":[]}',
        }

    monkeypatch.setattr("app.graph.planner.create_plan_with_llm", fake_plan)

    async def fake_execute(state, **kwargs):
        tools = {
            "get_my_orders": _tool("get_my_orders"),
            "search_products": _tool("search_products"),
        }
        return await agent_executor_mod.execute_agent_tools_node(
            state,
            tool_runner_fn=runner,
            tools_by_name=tools,
            authorization="Bearer test",
            roles=("User",),
        )

    monkeypatch.setattr("app.graph.nodes.run_execute_agent_tools_node", fake_execute)

    result = await run_chat_graph(
        "Check my latest order and find an alternative product",
        "conv-u3-agent",
        user_id="user-1",
        general_chat_fn=AsyncMock(return_value="should-not-run"),
    )
    assert result["route"] == "agent"
    assert result["plan_status"] == "valid"
    assert result["execution_status"] == "completed"
    assert result["tools_used"] == ["get_my_orders", "search_products"]
    assert "Outcome: completed" in result["final_answer"]
    assert "succeeded" in result["final_answer"]
    assert "No tools were executed yet" not in result["final_answer"]
