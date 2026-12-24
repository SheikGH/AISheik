"""
Helpers that mint short-lived internal JWTs for API tests.

These tokens match what ASP.NET Core's InternalAiTokenService issues.
"""

# Cell 1: imports
from datetime import datetime, timedelta, timezone

import jwt

from app.auth.internal_jwt import (
    NAME_ID_CLAIM,
    ROLE_CLAIM,
    TOKEN_USE_AI_INTERNAL,
    TOKEN_USE_CLAIM,
)

# Cell 2: defaults aligned with appsettings.Development.json / .env.example
TEST_INTERNAL_KEY = "ECommerceAI-Dev-Internal-AI-Key-Change-Me-32+"
TEST_ISSUER = "ECommerceAI.Backend"
TEST_AUDIENCE = "ECommerceAI.AiService"


# Cell 3: configure the AI service to trust the test signing key
def configure_internal_jwt(monkeypatch, *, key=TEST_INTERNAL_KEY):
    monkeypatch.setattr("app.config.INTERNAL_AI_JWT_KEY", key)
    monkeypatch.setattr("app.config.INTERNAL_AI_JWT_ISSUER", TEST_ISSUER)
    monkeypatch.setattr("app.config.INTERNAL_AI_JWT_AUDIENCE", TEST_AUDIENCE)
    monkeypatch.setattr("app.config.INTERNAL_AI_JWT_ALGORITHM", "HS256")


# Cell 4: mint one internal token
def mint_internal_token(
    *,
    subject: str,
    roles: list[str] | None = None,
    email: str | None = None,
    key: str = TEST_INTERNAL_KEY,
    issuer: str = TEST_ISSUER,
    audience: str = TEST_AUDIENCE,
    expires_minutes: int = 5,
    token_use: str = TOKEN_USE_AI_INTERNAL,
    include_name_id: bool = True,
) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": subject,
        "iat": now,
        "nbf": now - timedelta(seconds=5),
        "exp": now + timedelta(minutes=expires_minutes),
        "iss": issuer,
        "aud": audience,
        "jti": f"test-{subject}",
        TOKEN_USE_CLAIM: token_use,
        "correlation_id": "test-correlation",
    }
    if include_name_id and subject != "service":
        payload[NAME_ID_CLAIM] = subject
    if email:
        payload["email"] = email
    if roles:
        payload[ROLE_CLAIM] = roles if len(roles) > 1 else roles[0]
    return jwt.encode(payload, key, algorithm="HS256")


def auth_header_user(user_id: str = "11111111-1111-1111-1111-111111111111", role: str = "User") -> dict:
    token = mint_internal_token(subject=user_id, roles=[role], email="user@example.com")
    return {"Authorization": f"Bearer {token}"}


def auth_header_admin(user_id: str = "22222222-2222-2222-2222-222222222222") -> dict:
    token = mint_internal_token(subject=user_id, roles=["Admin"], email="admin@example.com")
    return {"Authorization": f"Bearer {token}"}


def auth_header_service() -> dict:
    token = mint_internal_token(subject="service", roles=["Service"], include_name_id=False)
    return {"Authorization": f"Bearer {token}"}
