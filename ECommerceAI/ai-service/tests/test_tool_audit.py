"""
Tests for app/security/tool_audit.py (Phase 3).

Audit must never log secrets and must never raise into tool execution.
"""

# Cell 1: imports
import logging

from app.auth.internal_jwt import AuthenticatedPrincipal
from app.auth.request_context import bind_request_auth, bind_request_conversation_id, reset_request_auth, reset_request_conversation_id
from app.security.tool_audit import audit_fields_from_cleaned_args, log_tool_execution


USER = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"


# Cell 2: safe field extraction


def test_audit_fields_from_cleaned_args_keeps_keys_and_safe_ids_only():
    fields = audit_fields_from_cleaned_args(
        "get_my_order_by_id",
        {"order_id": 42, "secret_should_not_matter": "x"},
    )
    assert "order_id" in fields
    assert fields["order_id"] == 42
    assert "secret_should_not_matter" in fields["arg_keys"]
    assert "x" not in str(fields.get("order_id"))


# Cell 3: structured log content


def test_log_tool_execution_includes_context_ids_not_secrets(caplog):
    principal = AuthenticatedPrincipal(
        subject=USER,
        user_id=USER,
        email="secret@example.com",
        roles=("User",),
        correlation_id="corr-abc",
        is_service=False,
    )
    tokens = bind_request_auth("Bearer super-secret-jwt", principal)
    conv = bind_request_conversation_id("conv-1")
    try:
        with caplog.at_level(logging.INFO):
            log_tool_execution(
                tool_name="get_my_orders",
                outcome="success",
                ok=True,
                arg_keys=["page", "page_size"],
                page=1,
                page_size=10,
                duration_ms=12.5,
            )
    finally:
        reset_request_conversation_id(conv)
        reset_request_auth(tokens)

    joined = " ".join(record.getMessage() for record in caplog.records)
    assert "event=mcp_tool_execution" in joined
    assert "tool=get_my_orders" in joined
    assert "outcome=success" in joined
    assert f"user_id={USER}" in joined
    assert "correlation_id=corr-abc" in joined
    assert "conversation_id=conv-1" in joined
    assert "arg_keys=page,page_size" in joined
    assert "super-secret-jwt" not in joined
    assert "secret@example.com" not in joined
    assert "Bearer" not in joined


def test_log_tool_execution_swallows_logging_failures(monkeypatch):
    # Step 1: force the logger to raise
    def boom(*args, **kwargs):
        raise RuntimeError("logger broken")

    monkeypatch.setattr("app.security.tool_audit.logger.info", boom)
    monkeypatch.setattr("app.security.tool_audit.logger.warning", boom)

    # Step 2: must not raise to the caller
    log_tool_execution(tool_name="search_products", outcome="success", ok=True)
