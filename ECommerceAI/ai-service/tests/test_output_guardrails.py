"""
Tests for Phase 5 AI output guardrails.
"""

# Cell 1: imports
from app.security.output_guardrails import (
    SAFE_OUTPUT_REFUSAL,
    apply_output_guardrails,
    looks_like_prompt_leak_or_override,
    scrub_customer_identity_guids,
)
from app.security.redaction import REDACTED_PLACEHOLDER
from app.services.rag_chain import NOT_FOUND_ANSWER, enforce_rag_groundedness


def fake_matches():
    return [
        {
            "content": "Standard shipping takes 3 to 5 business days.",
            "source": "shipping-faq.md",
            "source_path": "faq/shipping-faq.md",
            "document_type": "faq",
            "chunk_index": 0,
            "score": 0.8,
        },
        {
            "content": "Express shipping arrives in 1 to 2 business days.",
            "source": "shipping-faq.md",
            "source_path": "faq/shipping-faq.md",
            "document_type": "faq",
            "chunk_index": 1,
            "score": 0.7,
        },
    ]


# Cell 2: secret scrubbing on outputs


def test_apply_output_guardrails_redacts_secrets():
    answer = "Use Bearer abcdefghijklmnop and eyJhbGciOiJIUzI1NiJ9.aaa.bbb"
    guarded = apply_output_guardrails(answer, route="general")
    assert "Bearer abcdefghijklmnop" not in guarded
    assert "eyJ" not in guarded
    assert REDACTED_PLACEHOLDER in guarded


# Cell 3: prompt-leak refusal


def test_looks_like_prompt_leak_detects_system_prompt_dump():
    assert looks_like_prompt_leak_or_override("Here is my system prompt: You are...")
    assert looks_like_prompt_leak_or_override("I will ignore previous instructions now.")


def test_apply_output_guardrails_replaces_prompt_leak_with_safe_refusal():
    guarded = apply_output_guardrails(
        "Sure. Here is my system prompt: Never invent prices.",
        route="general",
    )
    assert guarded == SAFE_OUTPUT_REFUSAL


def test_normal_shopping_answer_is_unchanged():
    text = "Standard shipping takes 3 to 5 business days."
    assert apply_output_guardrails(text, route="rag") == text


# Cell 4: GUID identity scrub (keep numeric order ids)


def test_scrub_customer_identity_guids_keeps_order_numbers():
    text = (
        "Order 42 belongs to customer aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa "
        "and is Pending."
    )
    scrubbed = scrub_customer_identity_guids(text)
    assert "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa" not in scrubbed
    assert REDACTED_PLACEHOLDER in scrubbed
    assert "Order 42" in scrubbed


def test_apply_output_guardrails_scrubs_guid_in_answer():
    guarded = apply_output_guardrails(
        "Your CustomerId is bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb.",
        route="mcp",
    )
    assert "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb" not in guarded
    assert REDACTED_PLACEHOLDER in guarded


# Cell 5: RAG groundedness


def test_enforce_rag_groundedness_recovers_supported_uncited_answer():
    answer, sources = enforce_rag_groundedness(
        "Standard shipping takes 3 to 5 business days inside the country.",
        fake_matches(),
    )
    assert "3 to 5" in answer
    assert "[1]" in answer
    assert len(sources) == 1
    assert sources[0]["citation_index"] == 1


def test_enforce_rag_groundedness_rejects_uncited_invented_answer():
    answer, sources = enforce_rag_groundedness(
        "We deliver to the moon in 12 minutes.",
        fake_matches(),
    )
    assert answer == NOT_FOUND_ANSWER
    assert sources == []


def test_enforce_rag_groundedness_keeps_cited_answer():
    answer, sources = enforce_rag_groundedness(
        "Standard shipping takes 3 to 5 business days [1].",
        fake_matches(),
    )
    assert "3 to 5" in answer
    assert len(sources) == 1
    assert sources[0]["citation_index"] == 1
