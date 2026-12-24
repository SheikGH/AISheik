"""
Tests for app/services/reranker.py (Advanced RAG Step 3)

No real Ollama for the default path. LLM mode uses FakeListChatModel or a broken chain.
"""

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.services.reranker import (
    apply_llm_order,
    parse_rerank_order,
    rerank_matches,
    rerank_with_simple_scorer,
    simple_relevance_score,
)


# Cell 1: sample matches (deliberately in the wrong order for the question)


def sample_matches():
    return [
        {
            "content": "Payments are processed through approved gateways.",
            "source": "payments-faq.md",
            "source_path": "faq/payments-faq.md",
            "document_type": "faq",
            "chunk_index": 0,
            "score": 0.9,
            "chunk_id": "pay",
            "vector_score": 0.9,
        },
        {
            "content": "Standard shipping takes 3 to 5 business days inside the country.",
            "source": "shipping-faq.md",
            "source_path": "faq/shipping-faq.md",
            "document_type": "faq",
            "chunk_index": 0,
            "score": 0.7,
            "chunk_id": "ship",
            "vector_score": 0.7,
        },
    ]


# Cell 2: simple scorer


def test_simple_score_prefers_chunk_that_shares_question_words():
    # Step 1: two chunks; only shipping matches the question words
    matches = sample_matches()

    # Step 2: score against the original question
    ship = simple_relevance_score("How long does standard shipping take?", matches[1])
    pay = simple_relevance_score("How long does standard shipping take?", matches[0])

    # Step 3: shipping wins on keyword overlap with the original question
    assert ship > pay


def test_simple_rerank_reorders_and_cuts_to_top_k():
    # Step 1: payments is first in retrieval order, but shipping answers the question
    matches = sample_matches()

    # Step 2: simple rerank
    ranked = rerank_with_simple_scorer(
        "How long does standard shipping take?",
        matches,
        top_k=1,
    )

    # Step 3: only the shipping chunk remains, with rerank metadata
    assert len(ranked) == 1
    assert ranked[0]["source_path"] == "faq/shipping-faq.md"
    assert ranked[0]["rerank_method"] == "simple"
    assert "rerank_score" in ranked[0]


# Cell 3: LLM order parsing


def test_parse_rerank_order_reads_unique_valid_indexes():
    # Step 1: a messy model reply
    order = parse_rerank_order("Best: 2, 2, 1, 9, and maybe 3", candidate_count=3)

    # Step 2: valid unique 1-based indexes only
    assert order == [2, 1, 3]


def test_apply_llm_order_puts_chosen_passages_first():
    # Step 1: model says passage 2 is best
    matches = sample_matches()
    ranked = apply_llm_order(matches, [2, 1], top_k=2, method="llm")

    # Step 2: shipping first, then payments
    assert [match["chunk_id"] for match in ranked] == ["ship", "pay"]
    assert ranked[0]["rerank_method"] == "llm"


# Cell 4: main entry + fallback


async def test_rerank_disabled_keeps_retrieval_order(monkeypatch):
    # Step 1: rerank off
    monkeypatch.setattr("app.services.reranker.config.RERANK_ENABLED", False)
    matches = sample_matches()

    # Step 2: call the entry point
    ranked = await rerank_matches(
        "How long does standard shipping take?",
        matches,
        top_k=2,
        enabled=False,
    )

    # Step 3: original order is unchanged
    assert [match["chunk_id"] for match in ranked] == ["pay", "ship"]


async def test_llm_rerank_uses_model_order(monkeypatch):
    # Step 1: fake model returns "2,1"
    monkeypatch.setattr("app.services.reranker.config.RERANK_ENABLED", True)
    monkeypatch.setattr(
        "app.services.reranker.create_rerank_model",
        lambda _name: FakeListChatModel(responses=["2,1"]),
    )
    matches = sample_matches()

    # Step 2: llm mode
    ranked = await rerank_matches(
        "How long does standard shipping take?",
        matches,
        top_k=2,
        mode="llm",
        model="fake-rerank",
    )

    # Step 3: shipping first because the model listed 2 first
    assert [match["chunk_id"] for match in ranked] == ["ship", "pay"]
    assert ranked[0]["rerank_method"] == "llm"


async def test_llm_rerank_falls_back_to_simple_when_model_fails(monkeypatch):
    # Step 1: broken chain raises a connection error
    class BrokenChain:
        async def ainvoke(self, _inputs, config=None):
            raise ConnectionError("ollama is down")

    monkeypatch.setattr("app.services.reranker.config.RERANK_ENABLED", True)
    monkeypatch.setattr("app.services.reranker.build_rerank_chain", lambda _name: BrokenChain())
    matches = sample_matches()

    # Step 2: llm mode should fall back, not raise
    ranked = await rerank_matches(
        "How long does standard shipping take?",
        matches,
        top_k=1,
        mode="llm",
    )

    # Step 3: simple fallback still puts shipping first
    assert ranked[0]["source_path"] == "faq/shipping-faq.md"
    assert ranked[0]["rerank_method"] == "simple"
