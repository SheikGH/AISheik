"""
Phase 9 Unit 4 — workflow orchestration tests (offline, no Ollama).
"""

# Cell 1: imports
from unittest.mock import AsyncMock

from langchain_core.tools import StructuredTool

from app import config
from app.graph.plan_schema import AgentPlan, AgentTask
from app.graph.workflow_orchestrator import (
    format_workflow_summary,
    run_workflow_orchestrator,
    validate_workflow_dag,
)
from app.observability.deadline import bind_chat_deadline, reset_chat_deadline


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


# Cell 2: DAG / ready-queue


def test_validate_workflow_dag_accepts_out_of_list_order_deps():
    tasks = [
        AgentTask(id="t2", description="b", tool_name=None, depends_on=["t1"]),
        AgentTask(id="t1", description="a", tool_name=None),
    ]
    ok, err = validate_workflow_dag(tasks)
    assert ok is True
    assert err == ""


def test_validate_workflow_dag_rejects_cycle():
    tasks = [
        AgentTask(id="t1", description="a", tool_name=None, depends_on=["t2"]),
        AgentTask(id="t2", description="b", tool_name=None, depends_on=["t1"]),
    ]
    ok, err = validate_workflow_dag(tasks)
    assert ok is False
    assert "cycle" in err.lower()


async def test_linear_deps_complete_with_workflow_summary():
    plan = AgentPlan(
        goal="Find my recent order and suggest a replacement.",
        tasks=[
            AgentTask(id="t1", description="orders", tool_name="get_my_orders"),
            AgentTask(
                id="t2",
                description="search",
                tool_name="search_products",
                depends_on=["t1"],
            ),
            AgentTask(
                id="t3",
                description="present",
                tool_name=None,
                depends_on=["t2"],
            ),
        ],
    )
    outcome = await run_workflow_orchestrator(
        plan,
        user_question="Find my recent order and suggest a replacement",
        tools_by_name={
            "get_my_orders": _tool("get_my_orders"),
            "search_products": _tool("search_products"),
        },
        roles=("User",),
        authorization="Bearer test",
        user_id="user-1",
        tool_runner_fn=_ok_runner,
    )
    assert outcome["execution_status"] == "completed"
    assert outcome["tools_used"] == ["get_my_orders", "search_products"]
    summary = outcome["workflow_summary"]
    assert summary["completed_task_ids"] == ["t1", "t2", "t3"]
    assert summary["incomplete_task_ids"] == []
    assert summary["goal_outcome"] == "completed"
    text = format_workflow_summary(summary, outcome["task_results"])
    assert "Completed:" in text
    assert "Incomplete:" in text
    assert "No business facts were invented" in text


async def test_dep_listed_after_dependent_still_runs():
    plan = AgentPlan(
        goal="g",
        tasks=[
            AgentTask(id="t2", description="search", tool_name="search_products", depends_on=["t1"]),
            AgentTask(id="t1", description="cats", tool_name="get_categories"),
        ],
    )
    calls: list[str] = []

    async def runner(name, args, tools_by_name):
        calls.append(name)
        return await _ok_runner(name, args, tools_by_name)

    outcome = await run_workflow_orchestrator(
        plan,
        user_question="categories then products",
        tools_by_name={
            "get_categories": _tool("get_categories"),
            "search_products": _tool("search_products"),
        },
        tool_runner_fn=runner,
    )
    assert outcome["execution_status"] == "completed"
    assert calls == ["get_categories", "search_products"]


async def test_diamond_waits_for_both_deps():
    plan = AgentPlan(
        goal="g",
        tasks=[
            AgentTask(id="t1", description="cats", tool_name="get_categories"),
            AgentTask(id="t2", description="orders", tool_name="get_my_orders"),
            AgentTask(
                id="t3",
                description="present",
                tool_name=None,
                depends_on=["t1", "t2"],
            ),
        ],
    )
    outcome = await run_workflow_orchestrator(
        plan,
        user_question="orders and categories",
        tools_by_name={
            "get_categories": _tool("get_categories"),
            "get_my_orders": _tool("get_my_orders"),
        },
        roles=("User",),
        authorization="Bearer test",
        user_id="user-1",
        tool_runner_fn=_ok_runner,
    )
    assert outcome["execution_status"] == "completed"
    assert set(outcome["workflow_summary"]["completed_task_ids"]) == {"t1", "t2", "t3"}


async def test_failed_mid_chain_skips_dependents_independent_may_continue():
    plan = AgentPlan(
        goal="g",
        tasks=[
            AgentTask(id="t1", description="search", tool_name="search_products"),
            AgentTask(
                id="t2",
                description="present",
                tool_name=None,
                depends_on=["t1"],
            ),
            AgentTask(id="t3", description="cats", tool_name="get_categories"),
        ],
    )

    async def runner(name, args, tools_by_name):
        if name == "search_products":
            return {"ok": False, "tool_name": name, "content": "err", "raw_text": "err"}
        return await _ok_runner(name, args, tools_by_name)

    outcome = await run_workflow_orchestrator(
        plan,
        user_question="search and categories",
        tools_by_name={
            "search_products": _tool("search_products"),
            "get_categories": _tool("get_categories"),
        },
        tool_runner_fn=runner,
    )
    by_id = {item["task_id"]: item for item in outcome["task_results"]}
    assert by_id["t1"]["status"] == "failed"
    assert by_id["t2"]["status"] == "skipped"
    assert by_id["t3"]["status"] == "succeeded"
    assert outcome["tools_used"] == ["get_categories"]
    assert outcome["execution_status"] == "partial"


async def test_duplicate_tool_args_are_reused_not_reinvoked():
    plan = AgentPlan(
        goal="g",
        tasks=[
            AgentTask(id="t1", description="cats1", tool_name="get_categories"),
            AgentTask(id="t2", description="cats2", tool_name="get_categories"),
        ],
    )
    calls = {"n": 0}

    async def runner(name, args, tools_by_name):
        calls["n"] += 1
        return await _ok_runner(name, args, tools_by_name)

    outcome = await run_workflow_orchestrator(
        plan,
        user_question="categories twice",
        tools_by_name={"get_categories": _tool("get_categories")},
        tool_runner_fn=runner,
    )
    assert calls["n"] == 1
    assert outcome["task_results"][0]["detail_code"] == "success"
    assert outcome["task_results"][1]["detail_code"] == "reused_prior_result"
    assert outcome["tools_used"] == ["get_categories"]


async def test_clarification_stops_remaining():
    plan = AgentPlan(
        goal="g",
        tasks=[
            AgentTask(id="t1", description="one", tool_name="get_my_order_by_id"),
            AgentTask(
                id="t2",
                description="search",
                tool_name="search_products",
                depends_on=["t1"],
            ),
        ],
    )
    runner = AsyncMock()
    outcome = await run_workflow_orchestrator(
        plan,
        user_question="show my order details",  # no order id → args_unresolved + clarification
        tools_by_name={
            "get_my_order_by_id": _tool("get_my_order_by_id"),
            "search_products": _tool("search_products"),
        },
        roles=("User",),
        authorization="Bearer test",
        user_id="user-1",
        tool_runner_fn=runner,
    )
    runner.assert_not_called()
    assert outcome["workflow_summary"]["goal_outcome"] == "needs_clarification"
    by_id = {item["task_id"]: item for item in outcome["task_results"]}
    assert by_id["t1"]["status"] == "failed"
    assert by_id["t2"]["status"] == "skipped"
    assert by_id["t2"]["detail_code"] == "stopped_for_clarification"


async def test_deadline_exhausted_marks_remaining_skipped(monkeypatch):
    plan = AgentPlan(
        goal="g",
        tasks=[
            AgentTask(id="t1", description="cats", tool_name="get_categories"),
            AgentTask(id="t2", description="search", tool_name="search_products"),
        ],
    )

    # Bind an already-expired deadline (work remaining ~0)
    token = bind_chat_deadline(0.001)
    try:
        import time

        monkeypatch.setattr(
            "app.graph.workflow_orchestrator.remaining_work_seconds",
            lambda: 0.0,
        )
        outcome = await run_workflow_orchestrator(
            plan,
            user_question="cats and products",
            tools_by_name={
                "get_categories": _tool("get_categories"),
                "search_products": _tool("search_products"),
            },
            tool_runner_fn=_ok_runner,
        )
    finally:
        reset_chat_deadline(token)

    assert outcome["workflow_summary"]["blocked_reason"] == "deadline_exhausted"
    assert outcome["task_results"]
    assert all(item["status"] == "skipped" for item in outcome["task_results"])
    assert outcome["tools_used"] == []


async def test_workflow_step_limit(monkeypatch):
    monkeypatch.setattr(config, "AGENT_MAX_WORKFLOW_STEPS", 1)
    plan = AgentPlan(
        goal="g",
        tasks=[
            AgentTask(id="t1", description="cats", tool_name="get_categories"),
            AgentTask(id="t2", description="search", tool_name="search_products"),
        ],
    )
    outcome = await run_workflow_orchestrator(
        plan,
        user_question="cats and products",
        tools_by_name={
            "get_categories": _tool("get_categories"),
            "search_products": _tool("search_products"),
        },
        tool_runner_fn=_ok_runner,
        max_workflow_steps=1,
    )
    assert outcome["workflow_summary"]["blocked_reason"] == "workflow_step_limit"
    assert len([i for i in outcome["task_results"] if i["status"] == "succeeded"]) == 1
    assert any(i["detail_code"] == "workflow_step_limit" for i in outcome["task_results"])


async def test_summary_does_not_invent_prices():
    summary = {
        "goal": "Find replacement",
        "goal_outcome": "partial",
        "completed_task_ids": ["t1"],
        "incomplete_task_ids": ["t2"],
        "blocked_reason": "",
        "clarification_question": "",
        "execution_status": "partial",
    }
    text = format_workflow_summary(
        summary,
        [
            {
                "task_id": "t1",
                "tool_name": "get_my_orders",
                "status": "succeeded",
                "detail_code": "success",
                "output_preview": '{"items":[{"Id":1}]}',
            },
            {
                "task_id": "t2",
                "tool_name": "search_products",
                "status": "failed",
                "detail_code": "tool_failed",
                "output_preview": "",
            },
        ],
    )
    assert "$" not in text
    assert "invented" in text.lower() or "No business facts were invented" in text
