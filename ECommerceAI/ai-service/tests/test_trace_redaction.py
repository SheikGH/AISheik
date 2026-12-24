"""
Tests for Phase 6 LangSmith trace redaction.
"""

# Cell 1: imports
from app.observability.trace_redaction import (
    process_traceable_outputs,
    redact_trace_payload,
    redact_trace_text,
)
from app.security.redaction import REDACTED_PLACEHOLDER


# Cell 2: secret / PII scrubbing


def test_redact_trace_text_scrubs_secrets_and_email():
    text = "Bearer abcdefghijklmnop email me at shopper@example.com"
    cleaned = redact_trace_text(text)
    assert "Bearer abcdefghijklmnop" not in cleaned
    assert "shopper@example.com" not in cleaned
    assert REDACTED_PLACEHOLDER in cleaned


def test_redact_trace_text_scrubs_guid_by_default():
    text = "Customer aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa placed order 42"
    cleaned = redact_trace_text(text)
    assert "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa" not in cleaned
    assert "Order 42".lower() in cleaned.lower() or "42" in cleaned


def test_redact_trace_payload_preserves_user_id_guid():
    payload = {
        "user_id": "11111111-1111-1111-1111-111111111111",
        "conversation_id": "conv-1",
        "message": "Customer aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa wrote hello",
        "authorization": "Bearer should-never-upload",
        "email": "hidden@example.com",
    }
    cleaned = redact_trace_payload(payload)
    assert cleaned["user_id"] == "11111111-1111-1111-1111-111111111111"
    assert cleaned["conversation_id"] == "conv-1"
    assert "authorization" not in cleaned
    assert "email" not in cleaned
    assert "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa" not in cleaned["message"]


def test_redact_trace_payload_scrubs_nested_values():
    payload = {
        "messages": [
            {"role": "user", "content": "token eyJhbGciOiJIUzI1NiJ9.aaa.bbb"},
        ],
        "api_key": "sk-should-drop",
    }
    cleaned = redact_trace_payload(payload)
    assert "api_key" not in cleaned
    assert "eyJ" not in cleaned["messages"][0]["content"]
    assert REDACTED_PLACEHOLDER in cleaned["messages"][0]["content"]


def test_process_traceable_outputs_wraps_list_results():
    outputs = [{"content": "Bearer abcdefghijklmnop", "source": "shipping-faq.md"}]
    cleaned = process_traceable_outputs(outputs)
    assert "output" in cleaned
    assert "Bearer abcdefghijklmnop" not in str(cleaned)


def test_build_privacy_aware_client_sets_anonymizer(monkeypatch):
    from app.observability import langsmith_setup

    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_ENDPOINT", "")
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_WORKSPACE_ID", "")
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_API_KEY", "lsv2_pt_test_key")

    client = langsmith_setup.build_privacy_aware_client()
    assert callable(client._anonymizer)
    scrubbed = client._anonymizer(
        {"question": "Bearer abcdefghijklmnop", "password": "nope"}
    )
    assert "password" not in scrubbed
    assert "Bearer abcdefghijklmnop" not in scrubbed["question"]
