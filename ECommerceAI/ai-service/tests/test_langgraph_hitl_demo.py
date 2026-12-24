"""
Unit tests for the standalone Human-in-the-Loop (HITL) sample workflow (Phase F).

Verifies:
  1) Graph pauses at human_approval via LangGraph interrupt() and exposes review payload
  2) Resuming with approved=True completes the simulated action branch
  3) Resuming with approved=False completes the rejected branch without executing
"""

# Cell 1: imports
from langgraph.checkpoint.memory import InMemorySaver

from app.graph.hitl_demo import (
    resume_sensitive_action_demo,
    start_sensitive_action_demo,
)


# Cell 2: pause on interrupt and resume with approval


async def test_hitl_demo_pauses_and_executes_simulated_action_when_approved():
    # Step 1: isolated in-memory checkpointer required for interrupt/resume
    saver = InMemorySaver()

    # Step 2: start the simulated refund workflow -> should pause at human_approval
    paused = await start_sensitive_action_demo(
        thread_id="hitl-approve-1",
        action_type="refund_order",
        order_id="ORD-1001",
        amount=49.99,
        reason="Damaged on arrival",
        checkpointer=saver,
    )

    # Step 3: verify the workflow paused and returned an interrupt payload
    assert "__interrupt__" in paused
    interrupt_payload = paused["__interrupt__"][0].value
    assert interrupt_payload["action_type"] == "refund_order"
    assert interrupt_payload["order_id"] == "ORD-1001"
    assert paused["status"] == "pending"

    # Step 4: resume the exact same thread with human approval
    completed = await resume_sensitive_action_demo(
        thread_id="hitl-approve-1",
        approved=True,
        reviewer_note="Verified damage photo.",
        checkpointer=saver,
    )

    # Step 5: verify simulated execution completed cleanly
    assert completed["approved"] is True
    assert completed["status"] == "approved_simulated"
    assert "[SIMULATED]" in completed["result_message"]
    assert "ORD-1001" in completed["result_message"]
    assert "Verified damage photo." in completed["result_message"]


# Cell 3: pause on interrupt and resume with rejection


async def test_hitl_demo_cancels_action_when_human_rejects():
    # Step 1: start a simulated order cancellation workflow
    saver = InMemorySaver()
    paused = await start_sensitive_action_demo(
        thread_id="hitl-reject-1",
        action_type="cancel_order",
        order_id="ORD-2002",
        amount=120.00,
        reason="Customer changed mind after shipment",
        checkpointer=saver,
    )
    assert "__interrupt__" in paused

    # Step 2: human rejects the sensitive action
    completed = await resume_sensitive_action_demo(
        thread_id="hitl-reject-1",
        approved=False,
        reviewer_note="Order already shipped.",
        checkpointer=saver,
    )

    # Step 3: verify rejected branch ran and action was not executed
    assert completed["approved"] is False
    assert completed["status"] == "rejected"
    assert "NOT executed" in completed["result_message"]
    assert "Order already shipped." in completed["result_message"]
