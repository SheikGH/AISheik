"""
Tests for Phase 4 secret redaction and related data-protection helpers.
"""

# Cell 1: imports
import logging

from app.observability import feedback
from app.security.redaction import REDACTED_PLACEHOLDER, redact_secret_like_text
from app.services.chat_service import build_chat_sources, to_langchain_message
from app.services.order_tools import minimize_order_payload_for_llm
from app.services.retrieval_service import resolve_metadata_filter
from app.models.schemas import ChatHistoryMessage


# Cell 2: shared scrubber


def test_redact_secret_like_text_covers_bearer_jwt_sk_lsv2():
    text = (
        "Bearer abcdefghijklmnop and "
        "eyJhbGciOiJIUzI1NiJ9.aaa.bbb and "
        "sk-abcdefghijklmnop and "
        "lsv2_abcdefghij"
    )
    scrubbed = redact_secret_like_text(text)
    assert "Bearer abcdefghijklmnop" not in scrubbed
    assert "eyJhbGciOiJIUzI1NiJ9.aaa.bbb" not in scrubbed
    assert "sk-abcdefghijklmnop" not in scrubbed
    assert "lsv2_abcdefghij" not in scrubbed
    assert scrubbed.count(REDACTED_PLACEHOLDER) >= 4


def test_redact_leaves_normal_shopping_text_alone():
    text = "How long does standard shipping take?"
    assert redact_secret_like_text(text) == text


def test_feedback_sanitize_uses_shared_redaction():
    text = feedback.sanitize_feedback_comment("see eyJhbGciOiJIUzI1NiJ9.aaa.bbb please")
    assert REDACTED_PLACEHOLDER in text
    assert "eyJ" not in text


# Cell 3: chat history scrubbing


def test_to_langchain_message_redacts_secrets():
    item = ChatHistoryMessage(
        role="user",
        content="My token is Bearer abcdefghijklmnop thanks",
    )
    message = to_langchain_message(item)
    assert "Bearer abcdefghijklmnop" not in message.content
    assert REDACTED_PLACEHOLDER in message.content


# Cell 4: order payload minimization


def test_minimize_order_payload_strips_customer_id():
    raw = '{"Id":7,"CustomerId":"aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa","Status":"Pending","Items":[]}'
    minimized = minimize_order_payload_for_llm(raw)
    assert "CustomerId" not in minimized
    assert '"Id": 7' in minimized or '"Id":7' in minimized
    assert "Pending" in minimized


def test_minimize_order_payload_leaves_non_json_alone():
    raw = '{"error":"not_found","detail":"Order was not found for this customer."}'
    # Still JSON — but no CustomerId; should round-trip without that field
    assert "CustomerId" not in minimize_order_payload_for_llm(raw)
    assert minimize_order_payload_for_llm("not-json") == "not-json"


# Cell 5: FAQ metadata guardrail


def test_resolve_metadata_filter_always_includes_faq_document_type(monkeypatch):
    monkeypatch.setattr("app.services.retrieval_service.config.RETRIEVAL_METADATA_FILTER", None)
    assert resolve_metadata_filter(None) == {"document_type": "faq"}
    # Multiple equalities become a Chroma $and list
    filtered = resolve_metadata_filter({"source_path": "faq/account-faq.md"})
    assert filtered == {
        "$and": [
            {"document_type": "faq"},
            {"source_path": "faq/account-faq.md"},
        ]
    }


# Cell 6: malformed source logging hygiene


def test_build_chat_sources_logs_keys_not_excerpt(caplog):
    with caplog.at_level(logging.WARNING):
        sources = build_chat_sources(
            {
                "rag_sources": [
                    {
                        "source": "bad.md",
                        "source_path": "faq/bad.md",
                        "excerpt": "SECRET_EXCERPT_SHOULD_NOT_LOG",
                        # missing required fields -> KnowledgeSource validation fails
                    }
                ]
            }
        )
    assert sources == []
    joined = " ".join(record.getMessage() for record in caplog.records)
    assert "SECRET_EXCERPT_SHOULD_NOT_LOG" not in joined
    assert "source_path=faq/bad.md" in joined or "faq/bad.md" in joined
