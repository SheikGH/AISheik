"""Shared helpers for LangGraph unit tests that need an owned thread_id."""

from app.graph.workflow import run_chat_graph

TEST_GRAPH_USER_ID = "test-user-11111111-1111-1111-111111111111"


async def run_owned_chat_graph(
    question: str,
    conversation_id: str,
    *,
    user_id: str = TEST_GRAPH_USER_ID,
    thread_id: str | None = None,
    **kwargs,
):
    owned = thread_id or f"{user_id}:{conversation_id}"
    return await run_chat_graph(
        question,
        conversation_id,
        thread_id=owned,
        user_id=user_id,
        **kwargs,
    )
