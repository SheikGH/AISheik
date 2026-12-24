"""
AI security helpers (prompt channels + tool audit).

Trusted instructions stay in server system prompts.
User text, client-seeded history, FAQ chunks, and tool results are untrusted data.
Tool audit logs outcomes without raw payloads or credentials.
"""

from app.security.prompt_channels import (
    UNTRUSTED_CONTENT_POLICY,
    UNTRUSTED_PRIOR_ASSISTANT_CLOSE_TAG,
    UNTRUSTED_PRIOR_ASSISTANT_OPEN_TAG,
    mark_client_history_untrusted,
    strip_channel_breakouts,
    wrap_untrusted_prior_assistant,
)
from app.security.output_guardrails import (
    SAFE_OUTPUT_REFUSAL,
    apply_output_guardrails,
    looks_like_prompt_leak_or_override,
    scrub_customer_identity_guids,
)
from app.security.redaction import REDACTED_PLACEHOLDER, redact_secret_like_text
from app.security.chat_audit import (
    CHAT_OUTCOMES,
    log_chat_execution,
    log_chat_execution_from_metrics,
    outcome_from_exception,
)
from app.security.tool_audit import audit_fields_from_cleaned_args, log_tool_execution

__all__ = [
    "CHAT_OUTCOMES",
    "REDACTED_PLACEHOLDER",
    "SAFE_OUTPUT_REFUSAL",
    "UNTRUSTED_CONTENT_POLICY",
    "UNTRUSTED_PRIOR_ASSISTANT_CLOSE_TAG",
    "UNTRUSTED_PRIOR_ASSISTANT_OPEN_TAG",
    "apply_output_guardrails",
    "audit_fields_from_cleaned_args",
    "log_chat_execution",
    "log_chat_execution_from_metrics",
    "log_tool_execution",
    "looks_like_prompt_leak_or_override",
    "mark_client_history_untrusted",
    "outcome_from_exception",
    "redact_secret_like_text",
    "scrub_customer_identity_guids",
    "strip_channel_breakouts",
    "wrap_untrusted_prior_assistant",
]
