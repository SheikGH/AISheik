"""
Phase 9 Unit 2 — agent planning and task decomposition tests.

Covers:
  1) Valid business goal -> valid structured plan (mocked LLM; no Ollama)
  2) Ordinary questions stay on existing chat routes
  3) Invalid structured output / unknown tools / bad deps / cycles / task limits
  4) Clarification and model-failure handling
  5) Planner never executes tools
"""

# Cell 1: imports
from unittest.mock import AsyncMock, patch

import pytest
from langchain_core.messages import AIMessage

from app import config
from app.graph.nodes import (
    generate_final_answer_node,
    route_question_node,
    select_route_edge,
    understand_question_node,
)
from app.graph.plan_schema import AgentPlan, AgentTask
from app.graph.plan_validator import validate_agent_plan
from app.graph.planner import looks_like_business_goal, plan_workflow_node
from app.graph.state import build_initial_turn_state
from tests.graph_helpers import run_owned_chat_graph as run_chat_graph


# Cell 2: sample plans


def _valid_order_alternative_plan() -> AgentPlan:
    return AgentPlan(
        goal="Check the latest order and find an alternative product.",
        intent="order_lookup_and_alternatives",
        tasks=[
            AgentTask(
                id="t1",
                description="Identify the customer's latest order.",
                tool_name="get_my_orders",
                depends_on=[],
            ),
            AgentTask(
                id="t2",
                description="Retrieve details for that order.",
                tool_name="get_my_order_by_id",
                depends_on=["t1"],
            ),
            AgentTask(
                id="t3",
                description="Identify the purchased product from the order.",
                tool_name=None,
                depends_on=["t2"],
            ),
            AgentTask(
                id="t4",
                description="Search for alternative products.",
                tool_name="search_products",
                depends_on=["t3"],
            ),
            AgentTask(
                id="t5",
                description="Present suitable options to the user.",
                tool_name=None,
                depends_on=["t4"],
            ),
        ],
    )


# Cell 3: intent detection and ordinary chat path


@pytest.mark.parametrize(
    "question",
    [
        "Check my latest order and find an alternative product",
        "Look up my recent order and suggest a replacement",
        "Find my last order then recommend similar items",
        "Create a plan to review my order and find cheaper alternatives",
    ],
)
def test_looks_like_business_goal_true(question):
    assert looks_like_business_goal(question) is True


@pytest.mark.parametrize(
    ("question", "expected_route"),
    [
        ("Hello!", "general"),
        ("What is the return policy?", "rag"),
        ("What laptops are available?", "mcp"),
        ("What are my orders?", "mcp"),
        ("Status of order 42", "mcp"),
        ("Show me available laptops and explain the return policy.", "mixed"),
    ],
)
async def test_ordinary_questions_stay_on_existing_chat_path(question, expected_route):
    # Step 1: understand + route with planning enabled
    state = build_initial_turn_state("conv-ordinary", question)
    state.update(understand_question_node(state))
    route_update = await route_question_node(state)
    state.update(route_update)

    # Step 2: ordinary single-capability questions must not enter the agent planner
    assert state["route"] == expected_route
    assert select_route_edge(state) == expected_route
    assert state["route"] != "agent"


async def test_business_goal_selects_agent_route():
    question = "Check my latest order and find an alternative product"
    state = build_initial_turn_state("conv-agent", question)
    state.update(understand_question_node(state))
    route_update = await route_question_node(state)
    state.update(route_update)
    assert state["route"] == "agent"
    assert select_route_edge(state) == "agent"


async def test_agent_route_disabled_falls_back_to_chat_rules(monkeypatch):
    monkeypatch.setattr(config, "AGENT_PLANNING_ENABLED", False)
    question = "Check my latest order and find an alternative product"
    state = build_initial_turn_state("conv-disabled", question)
    state.update(understand_question_node(state))
    route_update = await route_question_node(state)
    assert route_update["route"] != "agent"


# Cell 4: deterministic validator


def test_valid_plan_passes_validation():
    result = validate_agent_plan(_valid_order_alternative_plan())
    assert result.ok is True
    assert result.status == "valid"
    assert result.errors == ()


def test_unknown_tool_name_is_rejected():
    plan = AgentPlan(
        goal="Cancel my order",
        intent="cancel",
        tasks=[
            AgentTask(id="t1", description="Cancel order", tool_name="cancel_order"),
        ],
    )
    result = validate_agent_plan(plan)
    assert result.status == "invalid"
    assert any("not an approved" in err for err in result.errors)


def test_invalid_dependency_is_rejected():
    plan = AgentPlan(
        goal="Find alternatives",
        tasks=[
            AgentTask(id="t1", description="List orders", tool_name="get_my_orders"),
            AgentTask(
                id="t2",
                description="Search products",
                tool_name="search_products",
                depends_on=["missing_task"],
            ),
        ],
    )
    result = validate_agent_plan(plan)
    assert result.status == "invalid"
    assert any("unknown task id" in err for err in result.errors)


def test_circular_dependency_is_rejected():
    plan = AgentPlan(
        goal="Broken plan",
        tasks=[
            AgentTask(id="t1", description="A", tool_name=None, depends_on=["t2"]),
            AgentTask(id="t2", description="B", tool_name=None, depends_on=["t1"]),
        ],
    )
    result = validate_agent_plan(plan)
    assert result.status == "invalid"
    assert any("cycle" in err.lower() for err in result.errors)


def test_exceeding_task_limit_is_rejected(monkeypatch):
    monkeypatch.setattr(config, "AGENT_PLAN_MAX_TASKS", 2)
    plan = AgentPlan(
        goal="Too many tasks",
        tasks=[
            AgentTask(id="t1", description="One", tool_name=None),
            AgentTask(id="t2", description="Two", tool_name=None),
            AgentTask(id="t3", description="Three", tool_name=None),
        ],
    )
    result = validate_agent_plan(plan)
    assert result.status == "invalid"
    assert any("maximum allowed" in err for err in result.errors)


def test_missing_information_produces_clarification():
    plan = AgentPlan(
        goal="Find an alternative for an order",
        needs_clarification=True,
        clarification_question="Which order id should I use?",
        tasks=[],
    )
    result = validate_agent_plan(plan)
    assert result.needs_clarification is True
    assert result.clarification_question == "Which order id should I use?"


def test_invalid_structured_output_none_is_rejected():
    result = validate_agent_plan(None)
    assert result.status == "invalid"
    assert result.ok is False


# Cell 5: planning node + graph (mocked LLM; no live Ollama / no tools)


async def test_valid_business_goal_produces_structured_plan():
    plan = _valid_order_alternative_plan()

    async def fake_planner(_question: str) -> AgentPlan:
        return plan

    state = build_initial_turn_state(
        "conv-plan",
        "Check my latest order and find an alternative product",
    )
    state.update(understand_question_node(state))
    state["route"] = "agent"

    update = await plan_workflow_node(state, plan_llm_fn=fake_planner)
    assert update["plan_status"] == "valid"
    assert update["agent_plan"]["intent"] == "order_lookup_and_alternatives"
    assert len(update["agent_plan"]["tasks"]) == 5
    assert update["tools_used"] == []
    assert update["mcp_results"] == []
    assert update["mcp_answer"] == ""


async def test_clarification_plan_surfaces_question():
    async def fake_planner(_question: str) -> AgentPlan:
        return AgentPlan(
            goal="Replace an item",
            needs_clarification=True,
            clarification_question="Which order number should I check?",
        )

    general_chat = AsyncMock(return_value="should-not-run")
    state = build_initial_turn_state("conv-clarify", "Find a replacement for my order")
    state["route"] = "agent"
    state["user_question"] = "Find a replacement for my order"
    update = await plan_workflow_node(state, plan_llm_fn=fake_planner)
    assert update["plan_status"] == "needs_clarification"
    assert "order number" in update["clarification_question"].lower()

    state.update(update)
    final = await generate_final_answer_node(state, general_chat_fn=general_chat)
    assert "order number" in final["final_answer"].lower()
    general_chat.assert_not_called()


async def test_model_failure_is_handled_safely():
    async def failing_planner(_question: str) -> AgentPlan | None:
        return None

    state = build_initial_turn_state("conv-fail", "Check my latest order and find an alternative")
    state["route"] = "agent"
    state["user_question"] = "Check my latest order and find an alternative"
    update = await plan_workflow_node(state, plan_llm_fn=failing_planner)
    assert update["plan_status"] == "failed"
    assert update["tools_used"] == []

    state.update(update)
    final = await generate_final_answer_node(state)
    assert "could not" in final["final_answer"].lower() or "rephrase" in final["final_answer"].lower()


async def test_planner_never_executes_tools():
    # Step 1: patch MCP and order executors — they must never be touched by planning
    with (
        patch("app.services.mcp_client.execute_approved_tool", new_callable=AsyncMock) as mcp_exec,
        patch("app.graph.mcp_subgraph.ask_mcp_via_graph", new_callable=AsyncMock) as ask_mcp,
    ):

        async def fake_planner(_question: str) -> AgentPlan:
            return _valid_order_alternative_plan()

        state = build_initial_turn_state(
            "conv-no-tools",
            "Check my latest order and find an alternative product",
        )
        state["route"] = "agent"
        state["user_question"] = state["user_question"]
        update = await plan_workflow_node(state, plan_llm_fn=fake_planner)
        state.update(update)
        final = await generate_final_answer_node(state)

        assert update["plan_status"] == "valid"
        assert "No tools were executed yet" in final["final_answer"]
        mcp_exec.assert_not_called()
        ask_mcp.assert_not_called()


async def test_full_graph_agent_path_with_mocked_planner(monkeypatch):
    plan = _valid_order_alternative_plan()

    async def fake_create_plan(question: str, *, conversation_id: str | None = None):
        _ = conversation_id
        assert "alternative" in question.lower() or "order" in question.lower()
        return plan

    monkeypatch.setattr("app.graph.planner.create_plan_with_llm", fake_create_plan)
    monkeypatch.setattr("app.graph.nodes.app_config.AGENT_PLANNING_ENABLED", True)

    result = await run_chat_graph(
        "Check my latest order and find an alternative product",
        "conv-graph-agent",
        general_chat_fn=AsyncMock(return_value="should-not-be-used"),
    )

    assert result["route"] == "agent"
    assert result["plan_status"] == "valid"
    assert result["tools_used"] == []
    assert "No tools were executed yet" in result["final_answer"]
    assert isinstance(result["messages"][-1], AIMessage)


async def test_full_graph_ordinary_mcp_question_does_not_plan(monkeypatch):
    # Ensure a normal catalog question never enters planning even when planning is on
    monkeypatch.setattr(config, "AGENT_PLANNING_ENABLED", True)
    planned = AsyncMock(side_effect=AssertionError("planner must not run for ordinary mcp"))
    monkeypatch.setattr("app.graph.planner.create_plan_with_llm", planned)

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
        "conv-graph-mcp",
        general_chat_fn=AsyncMock(return_value="unused"),
    )

    assert result["route"] == "mcp"
    assert result["agent_plan"] is None
    assert result["plan_status"] == "none"
    planned.assert_not_called()
    fake_mcp.assert_awaited()
