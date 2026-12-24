"""
Per-request auth context for tool closures (not stored in LangGraph checkpoints).

The inbound Authorization header is set around run_chat and read when binding
ownership-scoped order tools. Cleared in a finally block so it never leaks across tasks.

Phase 3 also stores a validated correlation id and optional conversation id for tool audit.
"""

from __future__ import annotations

from contextvars import ContextVar, Token

from app.auth.internal_jwt import AuthenticatedPrincipal

_authorization: ContextVar[str | None] = ContextVar("ai_request_authorization", default=None)
_roles: ContextVar[tuple[str, ...]] = ContextVar("ai_request_roles", default=())
_user_id: ContextVar[str | None] = ContextVar("ai_request_user_id", default=None)
_correlation_id: ContextVar[str | None] = ContextVar("ai_request_correlation_id", default=None)
_conversation_id: ContextVar[str | None] = ContextVar("ai_request_conversation_id", default=None)

# Max length for trusted correlation / conversation ids stored in context
_MAX_CORRELATION_ID_LENGTH = 128


def normalize_correlation_id(value: str | None) -> str | None:
    """Keep only a short, single-line correlation id from trusted JWT/header sources."""
    if value is None:
        return None
    cleaned = str(value).strip()
    if not cleaned or len(cleaned) > _MAX_CORRELATION_ID_LENGTH:
        return None
    if any(ch in cleaned for ch in ("\r", "\n", "\0")):
        return None
    return cleaned


def bind_request_auth(
    authorization: str | None,
    principal: AuthenticatedPrincipal,
) -> tuple[Token, Token, Token, Token]:
    auth_token = _authorization.set(authorization)
    roles_token = _roles.set(tuple(principal.roles))
    user_token = _user_id.set(principal.user_id)
    correlation_token = _correlation_id.set(normalize_correlation_id(principal.correlation_id))
    return auth_token, roles_token, user_token, correlation_token


def reset_request_auth(tokens: tuple[Token, Token, Token, Token]) -> None:
    auth_token, roles_token, user_token, correlation_token = tokens
    _authorization.reset(auth_token)
    _roles.reset(roles_token)
    _user_id.reset(user_token)
    _correlation_id.reset(correlation_token)


def bind_request_conversation_id(conversation_id: str | None) -> Token:
    cleaned = (conversation_id or "").strip() or None
    if cleaned and len(cleaned) > _MAX_CORRELATION_ID_LENGTH:
        cleaned = cleaned[:_MAX_CORRELATION_ID_LENGTH]
    return _conversation_id.set(cleaned)


def reset_request_conversation_id(token: Token) -> None:
    _conversation_id.reset(token)


def get_request_authorization() -> str | None:
    return _authorization.get()


def get_request_roles() -> tuple[str, ...]:
    return _roles.get()


def get_request_user_id() -> str | None:
    return _user_id.get()


def get_request_correlation_id() -> str | None:
    return _correlation_id.get()


def get_request_conversation_id() -> str | None:
    return _conversation_id.get()
