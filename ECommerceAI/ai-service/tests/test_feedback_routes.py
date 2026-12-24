"""
Tests for POST /api/ai/feedback (Angular thumbs via ASP.NET → Python).

Ownership authorization lives in ASP.NET; Python requires a valid internal JWT.
"""

from unittest.mock import MagicMock

from app.observability import feedback as feedback_mod
from tests.auth_helpers import auth_header_user, mint_internal_token


def test_score_from_rating():
    assert feedback_mod.score_from_rating("up") == 1.0
    assert feedback_mod.score_from_rating("down") == 0.0


def test_feedback_endpoint_accepts_when_helper_succeeds(client, monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.submit_run_feedback",
        MagicMock(return_value={"accepted": True, "reason": "ok"}),
    )

    response = client.post(
        "/api/ai/feedback",
        json={"run_id": "run-abc", "rating": "up", "comment": "Helpful shipping answer"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["accepted"] is True
    assert body["key"] == "user_thumb"
    assert body["detail"] is None


def test_feedback_endpoint_returns_accepted_false_when_helper_skips(client, monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.submit_run_feedback",
        MagicMock(return_value={"accepted": False, "reason": "tracing_off"}),
    )

    response = client.post(
        "/api/ai/feedback",
        json={"run_id": "run-xyz", "rating": "down"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["accepted"] is False
    assert "tracing" in (body["detail"] or "").lower()


def test_feedback_endpoint_requires_auth(anonymous_client):
    response = anonymous_client.post(
        "/api/ai/feedback",
        json={"run_id": "run-abc", "rating": "up"},
    )
    assert response.status_code == 401


def test_feedback_endpoint_rejects_invalid_internal_jwt(anonymous_client):
    token = mint_internal_token(
        subject="11111111-1111-1111-1111-111111111111",
        roles=["User"],
        key="wrong-key-that-is-long-enough-32chars!!",
    )
    response = anonymous_client.post(
        "/api/ai/feedback",
        json={"run_id": "run-abc", "rating": "up"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 401


def test_feedback_endpoint_rejects_expired_internal_jwt(anonymous_client):
    token = mint_internal_token(
        subject="11111111-1111-1111-1111-111111111111",
        roles=["User"],
        expires_minutes=-1,
    )
    response = anonymous_client.post(
        "/api/ai/feedback",
        json={"run_id": "run-abc", "rating": "up"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 401


def test_feedback_endpoint_rejects_blank_run_id(client):
    response = client.post(
        "/api/ai/feedback",
        json={"run_id": "   ", "rating": "up"},
    )
    assert response.status_code == 422


def test_feedback_endpoint_passes_verified_user_id(client, monkeypatch):
    captured = {}

    def fake_submit(run_id, score, **kwargs):
        captured["run_id"] = run_id
        captured["user_id"] = kwargs.get("user_id")
        return {"accepted": True, "reason": "ok"}

    monkeypatch.setattr("app.api.routes.submit_run_feedback", fake_submit)

    headers = auth_header_user("33333333-3333-3333-3333-333333333333")
    response = client.post(
        "/api/ai/feedback",
        json={"run_id": "run-abc", "rating": "up"},
        headers=headers,
    )

    assert response.status_code == 200
    assert captured["user_id"] == "33333333-3333-3333-3333-333333333333"


def test_feedback_endpoint_handles_upload_failure_safely(client, monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.submit_run_feedback",
        MagicMock(return_value={"accepted": False, "reason": "upload_failed"}),
    )

    response = client.post(
        "/api/ai/feedback",
        json={"run_id": "run-abc", "rating": "up"},
    )

    assert response.status_code == 200
    assert response.json()["accepted"] is False
    assert "upload" in (response.json()["detail"] or "").lower()
