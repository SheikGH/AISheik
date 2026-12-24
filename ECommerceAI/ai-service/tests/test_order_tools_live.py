"""
Unit 3 live smoke for ownership-scoped orders.

Auto-skips when ASP.NET (and optionally Ollama) are offline so CI/offline suites stay green.
"""

from __future__ import annotations

import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import app
from tests.auth_helpers import auth_header_user, mint_internal_token

BACKEND_URL = "http://localhost:5006"
SEED_USER_EMAIL = "user@ecommerce.ai"
SEED_USER_PASSWORD = "User123!"


def require_backend() -> None:
    try:
        response = httpx.get(f"{BACKEND_URL}/api/categories?isActive=true", timeout=3.0)
        if response.status_code != 200:
            pytest.skip("ASP.NET Core backend is not healthy; skipping live order smoke.")
    except httpx.HTTPError:
        pytest.skip("ASP.NET Core backend is not running on port 5006; skipping live order smoke.")


def require_ollama_for_chat() -> None:
    try:
        ollama_res = httpx.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=3.0)
        if ollama_res.status_code != 200:
            pytest.skip("Local Ollama is not healthy; skipping live chat order smoke.")
        names = [item.get("name", "") for item in ollama_res.json().get("models", [])]
        if not any(name == config.OLLAMA_MODEL or name.startswith(config.OLLAMA_MODEL + ":") for name in names):
            pytest.skip(f"Ollama model '{config.OLLAMA_MODEL}' is not installed; skipping live chat order smoke.")
    except httpx.HTTPError:
        pytest.skip("Local Ollama is not running; skipping live chat order smoke.")


def _login(email: str, password: str) -> dict:
    response = httpx.post(
        f"{BACKEND_URL}/api/auth/login",
        json={"email": email, "password": password},
        timeout=10.0,
    )
    if response.status_code != 200:
        pytest.skip(f"Could not login as {email} (status {response.status_code}); seed user missing?")
    return response.json()


def _register_user() -> dict:
    email = f"order_live_{uuid.uuid4().hex[:10]}@example.com"
    response = httpx.post(
        f"{BACKEND_URL}/api/auth/register",
        json={"email": email, "password": "Password1", "fullName": "Order Live User"},
        timeout=10.0,
    )
    response.raise_for_status()
    return response.json()


def _internal_auth_header(user_id: str, *, role: str = "User") -> dict[str, str]:
    token = mint_internal_token(subject=user_id, roles=[role], email=None)
    return {"Authorization": f"Bearer {token}"}


def test_live_ai_internal_orders_seed_user_and_cross_user_isolation():
    """Direct ASP.NET /api/ai-internal/orders checks (no LLM)."""
    require_backend()

    seed = _login(SEED_USER_EMAIL, SEED_USER_PASSWORD)
    other = _register_user()
    seed_id = str(seed["userId"])
    other_id = str(other["userId"])

    seed_headers = _internal_auth_header(seed_id, role="User")
    other_headers = _internal_auth_header(other_id, role="User")

    # Seed user should see at least the demo order from DemoCustomerDataSeeder.
    list_res = httpx.get(f"{BACKEND_URL}/api/ai-internal/orders", headers=seed_headers, timeout=15.0)
    assert list_res.status_code == 200, list_res.text
    payload = list_res.json()
    assert payload.get("totalCount", 0) >= 1
    order_id = payload["items"][0]["id"]

    own = httpx.get(
        f"{BACKEND_URL}/api/ai-internal/orders/{order_id}",
        headers=seed_headers,
        timeout=15.0,
    )
    assert own.status_code == 200
    assert own.json()["customerId"].lower() == seed_id.lower()

    # Other user must not see seed user's order (404, not 403).
    blocked = httpx.get(
        f"{BACKEND_URL}/api/ai-internal/orders/{order_id}",
        headers=other_headers,
        timeout=15.0,
    )
    assert blocked.status_code == 404

    other_list = httpx.get(
        f"{BACKEND_URL}/api/ai-internal/orders",
        headers=other_headers,
        timeout=15.0,
    )
    assert other_list.status_code == 200
    assert other_list.json().get("totalCount", 0) == 0

    # Browser JWT must not work on the internal surface.
    browser_blocked = httpx.get(
        f"{BACKEND_URL}/api/ai-internal/orders",
        headers={"Authorization": f"Bearer {seed['token']}"},
        timeout=15.0,
    )
    assert browser_blocked.status_code == 401

    # Admin-only internal JWT must not pass InternalAiUser policy.
    admin_headers = _internal_auth_header(seed_id, role="Admin")
    admin_blocked = httpx.get(
        f"{BACKEND_URL}/api/ai-internal/orders",
        headers=admin_headers,
        timeout=15.0,
    )
    assert admin_blocked.status_code == 403


def test_live_chat_my_orders_via_ai_service():
    """Chat smoke: authenticated User asks 'What are my orders?' through the AI service."""
    require_backend()
    require_ollama_for_chat()

    seed = _login(SEED_USER_EMAIL, SEED_USER_PASSWORD)
    seed_id = str(seed["userId"])
    headers = auth_header_user(user_id=seed_id, role="User")

    with TestClient(app) as client:
        response = client.post(
            "/api/ai/chat",
            json={
                "message": "What are my orders?",
                "conversation_id": f"order-smoke-{uuid.uuid4().hex[:8]}",
            },
            headers=headers,
            timeout=180.0,
        )

    assert response.status_code == 200, response.text
    body = response.json()
    answer = (body.get("assistant_message") or "").lower()
    assert answer
    # Soft assertions: model should talk about the order or acknowledge the lookup.
    assert any(
        token in answer
        for token in ("order", "laptop", "pending", "total", "no orders", "purchased")
    ), answer
