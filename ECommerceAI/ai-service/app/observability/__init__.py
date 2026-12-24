"""
Optional LangSmith helpers.

Tracing is off by default. Import from langsmith_setup for configure and run-config helpers.
"""

from app.observability.feedback import score_from_rating, submit_run_feedback
from app.observability.langsmith_setup import (
    attach_parent_callbacks,
    build_graph_run_config,
    build_langchain_config,
    build_privacy_aware_client,
    build_run_config,
    configure_langsmith,
    extract_parent_trace_config,
    is_tracing_enabled,
    safe_metadata,
)
from app.observability.trace_redaction import (
    process_traceable_outputs,
    redact_trace_payload,
    redact_trace_text,
    redact_trace_value,
)

__all__ = [
    "attach_parent_callbacks",
    "build_graph_run_config",
    "build_langchain_config",
    "build_privacy_aware_client",
    "build_run_config",
    "configure_langsmith",
    "extract_parent_trace_config",
    "is_tracing_enabled",
    "process_traceable_outputs",
    "redact_trace_payload",
    "redact_trace_text",
    "redact_trace_value",
    "safe_metadata",
    "score_from_rating",
    "submit_run_feedback",
]
