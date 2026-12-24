"""
Conversation ownership (Phase 3).

User A and User B can share the same public conversation_id string,
but LangGraph checkpoints are isolated by owned thread_id = "{user_id}:{conversation_id}".
"""

from unittest.mock import AsyncMock

from tests.auth_helpers import auth_header_user


def test_same_conversation_id_is_isolated_per_user(client, monkeypatch):
    # Step 1: capture the thread_id passed into the graph for two different users
    captured: list[str] = []

    async def fake_graph(**kwargs):
        captured.append(kwargs.get("thread_id") or "")
        return {"final_answer": "OK", "route": "general", "rag_sources": []}

    monkeypatch.setattr("app.services.chat_service.run_chat_graph", fake_graph)

    # Step 2: User A chats with conversation_id shared-1
    user_a = auth_header_user("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
    response_a = client.post(
        "/api/ai/chat",
        json={"message": "Hi from A", "conversation_id": "shared-1"},
        headers=user_a,
    )
    assert response_a.status_code == 200
    assert response_a.json()["conversation_id"] == "shared-1"

    # Step 3: User B uses the same public conversation_id
    user_b = auth_header_user("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
    response_b = client.post(
        "/api/ai/chat",
        json={"message": "Hi from B", "conversation_id": "shared-1"},
        headers=user_b,
    )
    assert response_b.status_code == 200
    assert response_b.json()["conversation_id"] == "shared-1"

    # Step 4: checkpoint thread ids must differ (ownership binding)
    assert captured[0].startswith("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa:")
    assert captured[1].startswith("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb:")
    assert captured[0] != captured[1]


def test_invalid_conversation_id_is_rejected(client, monkeypatch):
    monkeypatch.setattr(
        "app.services.chat_service.run_chat_graph",
        AsyncMock(return_value={"final_answer": "OK", "route": "general", "rag_sources": []}),
    )
    response = client.post(
        "/api/ai/chat",
        json={"message": "Hi", "conversation_id": "bad:id"},
    )
    assert response.status_code == 400
