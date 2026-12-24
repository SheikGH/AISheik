"""
Phase 9 Unit 5 — Human-in-the-Loop approval tests (offline, no Ollama).

Covers:
  1) Consequential-action detection
  2) Feature flag off → no HITL edge
  3) Graph pauses at interrupt with approval payload
  4) Approve → simulated action only
  5) Reject → no execution
  6) Expired approval blocked
  7) Replay / duplicate decision blocked
  8) Cross-user resume ownership denied
"""

# Cell 1: imports
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from app import config
from app.graph.approval import (
    execute_simulated_action_node,
    human_approval_node,
    infer_action_type,
    looks_like_consequential_action,
    prepare_approval_node,
    reject_action_node,
)
from app.graph.nodes import route_question_node, select_after_plan_edge
from app.graph.plan_schema import AgentPlan, AgentTask
from app.graph.state import build_initial_turn_state
from app.graph.workflow import resume_approval_graph, run_chat_graph
from tests.graph_helpers import TEST_GRAPH_USER_ID


USER = TEST_GRAPH_USER_ID


def _cancel_plan() -> AgentPlan:
    return AgentPlan(
        goal="Cancel order 42 after human approval.",
        intent="cancel_order",
        tasks=[
            AgentTask(
                id="t1",
                description="Cancel order 42",
                tool_name="cancel_order",
                depends_on=[],
                requires_approval=True,
            )
        ],
    )


async def _fake_plan_llm(*_args, **_kwargs) -> AgentPlan:
    return _cancel_plan()


# Cell 2: helpers / routing


@pytest.mark.parametrize(
    "question",
    [
        "Please cancel order 42",
        "I want a refund for order 99",
        "Place an order for the laptop",
        "Can you cancel my order number 7?",
    ],
)
def test_looks_like_consequential_action_true(question):
    assert looks_like_consequential_action(question) is True


@pytest.mark.parametrize(
    ("question", "action"),
    [
        ("Refund order 5", "refund_order"),
        ("Cancel order 5", "cancel_order"),
        ("Place order for shoes", "place_order"),
    ],
)
def test_infer_action_type(question, action):
    assert infer_action_type(question) == action


async def test_hitl_flag_off_keeps_cancel_off_agent_hitl(monkeypatch):
    monkeypatch.setattr(config, "AGENT_HITL_ENABLED", False)
    monkeypatch.setattr(config, "AGENT_PLANNING_ENABLED", False)
    state = build_initial_turn_state("c1", "Please cancel order 42", user_id=USER)
    # Without HITL/planning, cancel wording typically hits RAG rules — not agent HITL
    routed = await route_question_node(state)
    assert routed["route"] != "agent" or "HITL" not in (routed.get("route_reason") or "")


async def test_hitl_flag_on_routes_consequential_to_agent(monkeypatch):
    monkeypatch.setattr(config, "AGENT_HITL_ENABLED", True)
    state = build_initial_turn_state("c1", "Please cancel order 42", user_id=USER)
    routed = await route_question_node(state)
    assert routed["route"] == "agent"
    assert "HITL" in routed["route_reason"]


async def test_select_after_plan_edge_prepare_when_hitl(monkeypatch):
    monkeypatch.setattr(config, "AGENT_HITL_ENABLED", True)
    monkeypatch.setattr(config, "AGENT_TOOL_EXECUTION_ENABLED", True)
    state = {
        "user_question": "Cancel order 42",
        "plan_status": "invalid",
        "agent_plan": None,
    }
    assert select_after_plan_edge(state) == "prepare_approval"


async def test_select_after_plan_edge_skips_hitl_when_flag_off(monkeypatch):
    monkeypatch.setattr(config, "AGENT_HITL_ENABLED", False)
    monkeypatch.setattr(config, "AGENT_TOOL_EXECUTION_ENABLED", False)
    state = {
        "user_question": "Cancel order 42",
        "plan_status": "valid",
        "agent_plan": _cancel_plan().model_dump(),
    }
    assert select_after_plan_edge(state) == "generate_final_answer"


# Cell 3: prepare / simulate / reject nodes


def test_prepare_approval_payload_has_summary_and_expiry(monkeypatch):
    monkeypatch.setattr(config, "AGENT_APPROVAL_EXPIRY_MINUTES", 15)
    state = build_initial_turn_state("c1", "Cancel order 42", user_id=USER)
    update = prepare_approval_node(state)
    approval = update["approval"]
    assert update["awaiting_approval"] is True
    assert approval["action_type"] == "cancel_order"
    assert approval["order_id"] == "42"
    assert approval["status"] == "pending"
    assert approval["consumed"] is False
    assert "SIMULATED" in approval["summary"]
    assert approval["approval_id"]
    assert approval["expires_at"]


async def test_execute_simulated_never_claims_live_write():
    state = {
        "approval": {
            "approval_id": "a1",
            "action_type": "cancel_order",
            "order_id": "42",
            "reviewer_note": "ok",
            "status": "pending",
        }
    }
    update = await execute_simulated_action_node(state)
    assert "[SIMULATED]" in update["final_answer"]
    assert "No live store data was changed" in update["final_answer"]
    assert update["approval"]["status"] == "approved_simulated"


def test_reject_action_message():
    state = {
        "approval": {
            "approval_id": "a1",
            "action_type": "refund_order",
            "order_id": "7",
            "reviewer_note": "Not eligible",
            "status": "pending",
        }
    }
    update = reject_action_node(state)
    assert "NOT executed" in update["final_answer"]
    assert update["approval"]["status"] == "rejected"


def test_human_approval_blocks_expired_before_interrupt():
    expired = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    state = {
        "approval": {
            "approval_id": "exp-1",
            "action_type": "cancel_order",
            "order_id": "1",
            "status": "pending",
            "expires_at": expired,
            "consumed": False,
        }
    }
    update = human_approval_node(state)
    assert update["approval"]["status"] == "expired"
    assert update["awaiting_approval"] is False
    assert "expired" in update["final_answer"].lower()


# Cell 4: full graph interrupt / resume


async def test_graph_pauses_and_approves_simulated(monkeypatch):
    monkeypatch.setattr(config, "AGENT_HITL_ENABLED", True)
    monkeypatch.setattr(config, "AGENT_PLANNING_ENABLED", True)
    monkeypatch.setattr(config, "AGENT_TOOL_EXECUTION_ENABLED", False)
    monkeypatch.setattr("app.graph.planner.create_plan_with_llm", _fake_plan_llm)

    saver = InMemorySaver()
    conversation_id = "hitl-approve-conv"
    thread_id = f"{USER}:{conversation_id}"

    paused = await run_chat_graph(
        question="Please cancel order 42",
        conversation_id=conversation_id,
        checkpointer=saver,
        thread_id=thread_id,
        user_id=USER,
        general_chat_fn=AsyncMock(side_effect=AssertionError("general chat must not run")),
    )

    assert "__interrupt__" in paused
    assert paused.get("awaiting_approval") is True
    approval = paused.get("approval") or {}
    assert approval.get("status") == "pending"
    assert approval.get("order_id") == "42"
    approval_id = approval["approval_id"]

    completed = await resume_approval_graph(
        conversation_id=conversation_id,
        user_id=USER,
        thread_id=thread_id,
        approved=True,
        reviewer_note="Verified request.",
        approval_id=approval_id,
        checkpointer=saver,
        general_chat_fn=AsyncMock(side_effect=AssertionError("general chat must not run")),
    )

    assert completed.get("awaiting_approval") is False
    assert (completed.get("approval") or {}).get("status") == "approved_simulated"
    assert "[SIMULATED]" in (completed.get("final_answer") or "")
    assert "NOT executed" not in (completed.get("final_answer") or "")


async def test_graph_reject_does_not_simulate_success(monkeypatch):
    monkeypatch.setattr(config, "AGENT_HITL_ENABLED", True)
    monkeypatch.setattr(config, "AGENT_PLANNING_ENABLED", True)
    monkeypatch.setattr("app.graph.planner.create_plan_with_llm", _fake_plan_llm)

    saver = InMemorySaver()
    conversation_id = "hitl-reject-conv"
    thread_id = f"{USER}:{conversation_id}"

    paused = await run_chat_graph(
        question="Refund order 99",
        conversation_id=conversation_id,
        checkpointer=saver,
        thread_id=thread_id,
        user_id=USER,
        general_chat_fn=AsyncMock(side_effect=AssertionError("general chat must not run")),
    )
    approval_id = (paused.get("approval") or {})["approval_id"]

    completed = await resume_approval_graph(
        conversation_id=conversation_id,
        user_id=USER,
        thread_id=thread_id,
        approved=False,
        reviewer_note="Policy deny.",
        approval_id=approval_id,
        checkpointer=saver,
        general_chat_fn=AsyncMock(side_effect=AssertionError("general chat must not run")),
    )

    assert (completed.get("approval") or {}).get("status") == "rejected"
    assert "NOT executed" in (completed.get("final_answer") or "")
    assert "[SIMULATED]" not in (completed.get("final_answer") or "")


async def test_approval_replay_denied(monkeypatch):
    monkeypatch.setattr(config, "AGENT_HITL_ENABLED", True)
    monkeypatch.setattr(config, "AGENT_PLANNING_ENABLED", True)
    monkeypatch.setattr("app.graph.planner.create_plan_with_llm", _fake_plan_llm)

    saver = InMemorySaver()
    conversation_id = "hitl-replay-conv"
    thread_id = f"{USER}:{conversation_id}"

    paused = await run_chat_graph(
        question="Cancel order 3",
        conversation_id=conversation_id,
        checkpointer=saver,
        thread_id=thread_id,
        user_id=USER,
        general_chat_fn=AsyncMock(side_effect=AssertionError("general chat must not run")),
    )
    approval_id = (paused.get("approval") or {})["approval_id"]

    await resume_approval_graph(
        conversation_id=conversation_id,
        user_id=USER,
        thread_id=thread_id,
        approved=True,
        approval_id=approval_id,
        checkpointer=saver,
        general_chat_fn=AsyncMock(side_effect=AssertionError("general chat must not run")),
    )

    with pytest.raises(PermissionError, match="already decided|replay"):
        await resume_approval_graph(
            conversation_id=conversation_id,
            user_id=USER,
            thread_id=thread_id,
            approved=True,
            approval_id=approval_id,
            checkpointer=saver,
            general_chat_fn=AsyncMock(side_effect=AssertionError("general chat must not run")),
        )


async def test_cross_user_resume_denied(monkeypatch):
    monkeypatch.setattr(config, "AGENT_HITL_ENABLED", True)
    monkeypatch.setattr(config, "AGENT_PLANNING_ENABLED", True)
    monkeypatch.setattr("app.graph.planner.create_plan_with_llm", _fake_plan_llm)

    saver = InMemorySaver()
    conversation_id = "hitl-owner-conv"
    thread_id = f"{USER}:{conversation_id}"

    paused = await run_chat_graph(
        question="Cancel order 8",
        conversation_id=conversation_id,
        checkpointer=saver,
        thread_id=thread_id,
        user_id=USER,
        general_chat_fn=AsyncMock(side_effect=AssertionError("general chat must not run")),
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
            general_chat_fn=AsyncMock(side_effect=AssertionError("general chat must not run")),
        )


async def test_wrong_approval_id_denied(monkeypatch):
    monkeypatch.setattr(config, "AGENT_HITL_ENABLED", True)
    monkeypatch.setattr(config, "AGENT_PLANNING_ENABLED", True)
    monkeypatch.setattr("app.graph.planner.create_plan_with_llm", _fake_plan_llm)

    saver = InMemorySaver()
    conversation_id = "hitl-id-mismatch"
    thread_id = f"{USER}:{conversation_id}"

    await run_chat_graph(
        question="Cancel order 11",
        conversation_id=conversation_id,
        checkpointer=saver,
        thread_id=thread_id,
        user_id=USER,
        general_chat_fn=AsyncMock(side_effect=AssertionError("general chat must not run")),
    )

    with pytest.raises(PermissionError, match="Approval id"):
        await resume_approval_graph(
            conversation_id=conversation_id,
            user_id=USER,
            thread_id=thread_id,
            approved=True,
            approval_id="not-the-real-id",
            checkpointer=saver,
            general_chat_fn=AsyncMock(side_effect=AssertionError("general chat must not run")),
        )
