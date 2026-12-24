"""
Tests for app/services/query_rewriter.py (Advanced RAG Step 2)

No real Ollama — FakeListChatModel returns fixed rewrites.
"""

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.services.query_rewriter import clean_rewritten_query, rewrite_query_for_retrieval


# Cell 1: cleaning


def test_clean_rewritten_query_strips_quotes_and_extra_lines():
    # Step 1: a messy model reply
    cleaned = clean_rewritten_query('  "standard shipping time"\nNote: kept short  ')

    # Step 2: one clean search line
    assert cleaned == "standard shipping time"


# Cell 2: rewrite with a fake model


async def test_rewrite_query_uses_model_output(monkeypatch):
    # Step 1: replace the rewrite model with a fixed reply
    monkeypatch.setattr(
        "app.services.query_rewriter.create_rewrite_model",
        lambda: FakeListChatModel(responses=["shipping delivery time"]),
    )
    monkeypatch.setattr("app.services.query_rewriter.config.QUERY_REWRITE_ENABLED", True)

    # Step 2: rewrite a chatty question
    rewritten = await rewrite_query_for_retrieval("hey, how long will my package take??")

    # Step 3: the fake model text is used
    assert rewritten == "shipping delivery time"


async def test_rewrite_query_falls_back_when_disabled(monkeypatch):
    # Step 1: rewriting is off
    monkeypatch.setattr("app.services.query_rewriter.config.QUERY_REWRITE_ENABLED", False)

    # Step 2: ask for a rewrite
    rewritten = await rewrite_query_for_retrieval("How long does shipping take?")

    # Step 3: original question is kept
    assert rewritten == "How long does shipping take?"


async def test_rewrite_query_falls_back_on_empty_model_reply(monkeypatch):
    # Step 1: model returns blank text
    monkeypatch.setattr(
        "app.services.query_rewriter.create_rewrite_model",
        lambda: FakeListChatModel(responses=["   "]),
    )
    monkeypatch.setattr("app.services.query_rewriter.config.QUERY_REWRITE_ENABLED", True)

    # Step 2: rewrite
    original = "How do I reset my password?"
    rewritten = await rewrite_query_for_retrieval(original)

    # Step 3: fallback to the original
    assert rewritten == original


async def test_rewrite_query_falls_back_when_model_raises(monkeypatch):
    # Step 1: model construction works, but invoke fails
    class BrokenChain:
        async def ainvoke(self, _inputs, config=None):
            raise ConnectionError("ollama is down")

    monkeypatch.setattr("app.services.query_rewriter.config.QUERY_REWRITE_ENABLED", True)
    monkeypatch.setattr("app.services.query_rewriter.build_rewrite_chain", lambda: BrokenChain())

    # Step 2 / 3: original question is returned, not an exception
    rewritten = await rewrite_query_for_retrieval("Track my order")
    assert rewritten == "Track my order"
