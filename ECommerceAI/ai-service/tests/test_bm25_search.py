"""
Tests for app/services/bm25_search.py (Advanced RAG Step 2)

No ChromaDB or Ollama — pure keyword ranking helpers.
"""

from app.services.bm25_search import (
    rank_chunks_with_bm25,
    reciprocal_rank_fusion,
    tokenize_text,
)


# Cell 1: tokenizer


def test_tokenize_text_lowercases_and_drops_stopwords():
    # Step 1: a chatty question with filler words
    tokens = tokenize_text("How do I reset my Password?")

    # Step 2: meaningful words remain; filler words are gone
    assert tokens == ["reset", "password"]


# Cell 2: BM25 ranking


def test_bm25_ranks_the_chunk_with_matching_keywords_first():
    # Step 1: two FAQ chunks
    chunks = [
        {"chunk_id": "ship", "content": "Standard shipping takes 3 to 5 business days."},
        {"chunk_id": "account", "content": "Use Forgot Password on the login page."},
    ]

    # Step 2: ask about password reset
    ranked = rank_chunks_with_bm25("Forgot Password reset", chunks, top_n=2)

    # Step 3: only the account chunk has shared keywords
    assert len(ranked) == 1
    assert ranked[0][0] == "account"
    assert ranked[0][1] > 0


def test_bm25_returns_empty_when_query_has_no_content_words():
    # Step 1: only stopwords
    chunks = [{"chunk_id": "a", "content": "Standard shipping takes 3 to 5 business days."}]

    # Step 2: query collapses to no tokens
    ranked = rank_chunks_with_bm25("How do I?", chunks, top_n=5)

    # Step 3: nothing to rank
    assert ranked == []


# Cell 3: Reciprocal Rank Fusion


def test_rrf_prefers_ids_that_rank_well_in_both_lists():
    # Step 1: vector likes A then B; BM25 likes B then A
    fused = reciprocal_rank_fusion([["A", "B"], ["B", "A"]], rrf_k=60)

    # Step 2: both appear; B and A are close because each is rank 1 in one list
    assert {chunk_id for chunk_id, _score in fused} == {"A", "B"}
    assert fused[0][1] == fused[1][1]


def test_rrf_k_must_be_at_least_one():
    # Step 1: invalid fusion constant
    # Step 2 / 3: rejected clearly
    try:
        reciprocal_rank_fusion([["A"]], rrf_k=0)
        assert False, "expected ValueError"
    except ValueError:
        pass
