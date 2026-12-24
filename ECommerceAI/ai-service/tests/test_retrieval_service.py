"""
Tests for app/services/retrieval_service.py (RAG Phase C)

ChromaDB is REAL (temporary folder). Ingestion is the real Phase B pipeline.
Embeddings are a simple keyword vector, so "relevant" and "irrelevant" are predictable:
  - each keyword present in the text sets one number to 1
  - an extra "other" number is 1 only when no keyword is present
No Ollama is called, except in the "Ollama is down" test, which points at a dead port.
"""

import math

import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings
from langchain_ollama import OllamaEmbeddings

from app.services.exceptions import (
    OllamaConnectionError,
    VectorIndexOutdatedError,
    VectorStoreError,
)
from app.services.knowledge_ingestion import ingest_faq_documents
from app.services.retrieval_service import (
    is_relevant_hybrid_candidate,
    keep_relevant_matches,
    resolve_top_k,
    retrieve_relevant_chunks,
)

KEYWORDS = ["ship", "deliver", "password", "payment", "refund", "order", "return", "account", "cancel"]


# Cell 1: fake embeddings and test setup


def keyword_vector(text):
    # One number per keyword: 1.0 if the keyword appears in the text
    lowered = text.lower()
    counts = [1.0 if keyword in lowered else 0.0 for keyword in KEYWORDS]
    # Extra number: 1.0 only when no keyword matched, so a vector is never all zeros
    other = 0.0 if any(counts) else 1.0
    return counts + [other]


def fake_embed_documents(self, texts):
    return [keyword_vector(text) for text in texts]


async def fake_aembed_query(self, text):
    return keyword_vector(text)


def use_test_setup(monkeypatch, root, *, hybrid=True):
    # Step 1: FAQ files under root/ai-resources/faq, ChromaDB under root/chroma
    knowledge = root / "ai-resources"
    monkeypatch.setattr("app.services.document_loader.config.KNOWLEDGE_DIR", knowledge)
    monkeypatch.setattr("app.services.vector_store.config.CHROMA_DIR", root / "chroma")
    monkeypatch.setattr("app.services.vector_store.config.CHROMA_COLLECTION_NAME", "test_faq")

    # Step 2: chunks are embedded with the keyword vectors, with the standard settings
    monkeypatch.setattr("app.services.vector_store.create_embedding_model", lambda: FakeEmbeddings(size=10))
    monkeypatch.setattr(FakeEmbeddings, "embed_documents", fake_embed_documents)
    monkeypatch.setattr("app.services.text_chunker.config.CHUNK_SIZE", 500)
    monkeypatch.setattr("app.services.text_chunker.config.CHUNK_OVERLAP", 100)

    # Step 3: the retrieval threshold and top_k used by these tests
    monkeypatch.setattr("app.services.retrieval_service.config.RETRIEVAL_MIN_SCORE", 0.55)
    monkeypatch.setattr("app.services.retrieval_service.config.RETRIEVAL_TOP_K", 4)
    monkeypatch.setattr("app.services.retrieval_service.config.RETRIEVAL_CANDIDATE_POOL", 10)
    monkeypatch.setattr("app.services.retrieval_service.config.BM25_CANDIDATE_POOL", 10)
    monkeypatch.setattr("app.services.retrieval_service.config.RRF_K", 60)
    monkeypatch.setattr("app.services.retrieval_service.config.BM25_RESCUE_MIN_SCORE", 1.0)
    monkeypatch.setattr("app.services.retrieval_service.config.BM25_RESCUE_VECTOR_NEAR_MISS", 0.05)
    monkeypatch.setattr("app.services.retrieval_service.config.RETRIEVAL_METADATA_FILTER", None)

    # Step 4: tests control hybrid on/off; query rewrite and rerank stay off unless a test enables them
    monkeypatch.setattr("app.services.retrieval_service.config.HYBRID_RETRIEVAL_ENABLED", hybrid)
    monkeypatch.setattr("app.services.retrieval_service.config.QUERY_REWRITE_ENABLED", False)
    monkeypatch.setattr("app.services.retrieval_service.config.RERANK_ENABLED", False)
    monkeypatch.setattr("app.services.retrieval_service.config.RERANK_MODE", "simple")
    monkeypatch.setattr("app.services.retrieval_service.config.RERANK_CANDIDATES", 10)
    return knowledge


def use_question_vectors(monkeypatch):
    # Questions are embedded with the keyword vectors too (instead of a real Ollama call)
    monkeypatch.setattr(OllamaEmbeddings, "aembed_query", fake_aembed_query)


def write_faq(knowledge, name, text):
    faq = knowledge / "faq"
    faq.mkdir(parents=True, exist_ok=True)
    (faq / name).write_text(text, encoding="utf-8")


def write_three_faq_files(knowledge):
    write_faq(knowledge, "shipping-faq.md", "Standard shipping takes 3 to 5 business days.")
    write_faq(knowledge, "account-faq.md", "Use Forgot Password on the login page.")
    write_faq(knowledge, "payments-faq.md", "Payments are processed through approved gateways.")


# Cell 2: relevant and irrelevant questions


async def test_relevant_question_returns_the_right_file_with_its_source(tmp_path, monkeypatch):
    # Step 1: three FAQ files stored through the real ingestion
    knowledge = use_test_setup(monkeypatch, tmp_path)
    write_three_faq_files(knowledge)
    use_question_vectors(monkeypatch)
    await ingest_faq_documents()

    # Step 2: ask a shipping question
    matches = await retrieve_relevant_chunks("How long does shipping take?")

    # Step 3: the shipping file is the only match, with its real text and a high score
    # Example output: [{"source_path": "faq/shipping-faq.md", "score": 1.0, "content": "Standard shipping ..."}]
    assert len(matches) == 1
    assert matches[0]["source_path"] == "faq/shipping-faq.md"
    assert matches[0]["source"] == "shipping-faq.md"
    assert matches[0]["content"] == "Standard shipping takes 3 to 5 business days."
    assert matches[0]["score"] > 0.99


async def test_irrelevant_question_returns_no_sources(tmp_path, monkeypatch):
    # Step 1: stored FAQ files
    knowledge = use_test_setup(monkeypatch, tmp_path)
    write_three_faq_files(knowledge)
    use_question_vectors(monkeypatch)
    await ingest_faq_documents()

    # Step 2: a question the FAQ cannot answer
    matches = await retrieve_relevant_chunks("Write me a poem about the ocean.")

    # Step 3: nothing is returned, so the chat must not invent a source
    assert matches == []


async def test_every_match_comes_from_a_stored_file(tmp_path, monkeypatch):
    # Step 1: stored FAQ files
    knowledge = use_test_setup(monkeypatch, tmp_path)
    write_three_faq_files(knowledge)
    use_question_vectors(monkeypatch)
    await ingest_faq_documents()
    stored_paths = {"faq/shipping-faq.md", "faq/account-faq.md", "faq/payments-faq.md"}

    # Step 2: a question that matches two files
    matches = await retrieve_relevant_chunks("password payment refund")

    # Step 3: both matches are real stored files, and each one has its own text
    assert len(matches) == 2
    assert {match["source_path"] for match in matches} <= stored_paths
    assert all(match["content"] for match in matches)


# Cell 3: top_k and the threshold


async def test_top_k_limits_how_many_matches_are_returned(tmp_path, monkeypatch):
    # Step 1: stored FAQ files, and a question that matches two of them
    knowledge = use_test_setup(monkeypatch, tmp_path)
    write_three_faq_files(knowledge)
    use_question_vectors(monkeypatch)
    await ingest_faq_documents()

    # Step 2: ask for only one match, then use the config default (4)
    one = await retrieve_relevant_chunks("password payment refund", top_k=1)
    default = await retrieve_relevant_chunks("password payment refund")

    # Step 3: one match when asked for one; both matches with the default
    assert len(one) == 1
    assert len(default) == 2


async def test_threshold_removes_weak_matches_on_vector_only_path(tmp_path, monkeypatch):
    # Step 1: stored FAQ files, hybrid off so only cosine similarity decides
    knowledge = use_test_setup(monkeypatch, tmp_path, hybrid=False)
    write_three_faq_files(knowledge)
    use_question_vectors(monkeypatch)
    await ingest_faq_documents()

    # Step 2: raise the bar well above the partial match (about 0.577)
    monkeypatch.setattr("app.services.retrieval_service.config.RETRIEVAL_MIN_SCORE", 0.9)
    weak = await retrieve_relevant_chunks("password payment refund", use_hybrid=False)
    strong = await retrieve_relevant_chunks("How long does shipping take?", use_hybrid=False)

    # Step 3: the weak partial matches are removed, the exact match is kept
    assert weak == []
    assert [match["source_path"] for match in strong] == ["faq/shipping-faq.md"]


async def test_hybrid_rescues_exact_keywords_that_vectors_rank_weakly(tmp_path, monkeypatch):
    # Step 1: stored FAQ files with hybrid on
    knowledge = use_test_setup(monkeypatch, tmp_path, hybrid=True)
    write_three_faq_files(knowledge)
    use_question_vectors(monkeypatch)
    await ingest_faq_documents()

    # Step 2: a high vector threshold would drop partial vector hits, but BM25 still sees
    #   the exact words "password" and "payments" (same wording as the FAQ files).
    #   Tiny test corpora produce smaller BM25 scores, so keep rescue min low here.
    monkeypatch.setattr("app.services.retrieval_service.config.RETRIEVAL_MIN_SCORE", 0.9)
    monkeypatch.setattr("app.services.retrieval_service.config.BM25_RESCUE_MIN_SCORE", 0.1)
    monkeypatch.setattr(
        "app.services.retrieval_service.config.BM25_RESCUE_VECTOR_NEAR_MISS",
        0.9,
    )
    matches = await retrieve_relevant_chunks("password payments")

    # Step 3: hybrid still returns the keyword-matching FAQ files and keeps their ids
    assert {match["source_path"] for match in matches} == {
        "faq/account-faq.md",
        "faq/payments-faq.md",
    }
    assert all(match.get("chunk_id") for match in matches)
    assert all(match.get("bm25_score", 0) > 0 for match in matches)


async def test_metadata_filter_limits_which_files_can_match(tmp_path, monkeypatch):
    # Step 1: three FAQ files stored
    knowledge = use_test_setup(monkeypatch, tmp_path, hybrid=True)
    write_three_faq_files(knowledge)
    use_question_vectors(monkeypatch)
    await ingest_faq_documents()

    # Step 2: ask a broad keyword question, but only allow the account file
    matches = await retrieve_relevant_chunks(
        "password payment refund",
        metadata_filter={"source_path": "faq/account-faq.md"},
    )

    # Step 3: only the filtered file is returned
    assert len(matches) == 1
    assert matches[0]["source_path"] == "faq/account-faq.md"
    assert matches[0]["chunk_id"]


async def test_rerank_puts_the_best_chunk_first_for_the_original_question(tmp_path, monkeypatch):
    # Step 1: store FAQ files; enable simple rerank
    knowledge = use_test_setup(monkeypatch, tmp_path, hybrid=True)
    write_three_faq_files(knowledge)
    use_question_vectors(monkeypatch)
    await ingest_faq_documents()
    monkeypatch.setattr("app.services.retrieval_service.config.RERANK_ENABLED", True)

    # Step 2: ask about shipping (hybrid may also surface other keyword noise)
    matches = await retrieve_relevant_chunks(
        "How long does standard shipping take?",
        top_k=2,
        use_rerank=True,
    )

    # Step 3: shipping is first after rerank against the original question
    assert matches
    assert matches[0]["source_path"] == "faq/shipping-faq.md"
    assert matches[0].get("rerank_method") == "simple"
    assert "rerank_score" in matches[0]


def test_keep_relevant_matches_drops_nan_and_sorts_best_first():
    # Step 1: fake search results (already a Document and a similarity score each)
    def doc(path):
        return Document(
            page_content=f"text of {path}",
            metadata={"source": path.split("/")[-1], "source_path": path, "document_type": "faq", "chunk_index": 0},
        )

    pairs = [(doc("faq/a.md"), 0.6), (doc("faq/b.md"), float("nan")), (doc("faq/c.md"), 0.9), (doc("faq/d.md"), 0.3)]

    # Step 2: keep matches at or above 0.5, at most 2
    kept = keep_relevant_matches(pairs, top_k=2, min_score=0.5)

    # Step 3: NaN and the weak match are gone; the best one comes first
    assert [match["source_path"] for match in kept] == ["faq/c.md", "faq/a.md"]
    assert not any(math.isnan(match["score"]) for match in kept)


def test_top_k_must_be_at_least_one():
    # Step 1: zero matches would make retrieval useless
    # Step 2: resolve it
    # Step 3: rejected with a clear message
    with pytest.raises(ValueError):
        resolve_top_k(0)


def test_bm25_rescue_rejects_weak_keyword_noise(monkeypatch):
    # Step 1: live-tuning defaults
    monkeypatch.setattr("app.services.retrieval_service.config.BM25_RESCUE_MIN_SCORE", 2.0)
    monkeypatch.setattr("app.services.retrieval_service.config.BM25_RESCUE_VECTOR_NEAR_MISS", 0.05)

    # Step 2: weak vector neighbor + weak BM25 must not be revived
    assert (
        is_relevant_hybrid_candidate(vector_score=0.40, bm25_score=0.9, min_score=0.55)
        is False
    )

    # Step 3: near-miss vector + strong BM25 is allowed (Forgot Password style)
    assert (
        is_relevant_hybrid_candidate(vector_score=0.53, bm25_score=3.8, min_score=0.55)
        is True
    )

    # Step 4: pure strong BM25 with no vector hit is allowed
    assert (
        is_relevant_hybrid_candidate(vector_score=None, bm25_score=2.5, min_score=0.55)
        is True
    )


# Cell 4: empty and missing data


async def test_empty_question_is_rejected(tmp_path, monkeypatch):
    # Step 1: nothing to search; spaces only
    use_test_setup(monkeypatch, tmp_path)
    use_question_vectors(monkeypatch)

    # Step 2 and 3: rejected before any search happens
    with pytest.raises(ValueError):
        await retrieve_relevant_chunks("   ")


async def test_no_stored_documents_returns_an_empty_list(tmp_path, monkeypatch):
    # Step 1: ChromaDB exists but nothing was ingested
    use_test_setup(monkeypatch, tmp_path)
    use_question_vectors(monkeypatch)

    # Step 2: ask a question
    matches = await retrieve_relevant_chunks("How long does shipping take?")

    # Step 3: an empty list, not an error
    assert matches == []


# Cell 5: failures


async def test_chromadb_unavailable_raises_vector_store_error(tmp_path, monkeypatch):
    # Step 1: the question embeds fine, but ChromaDB cannot open
    use_test_setup(monkeypatch, tmp_path)
    use_question_vectors(monkeypatch)

    def broken_chroma(**kwargs):
        raise RuntimeError("database file is locked")

    monkeypatch.setattr("app.services.vector_store.Chroma", broken_chroma)

    # Step 2 and 3: a clear VectorStoreError
    with pytest.raises(VectorStoreError):
        await retrieve_relevant_chunks("How long does shipping take?")


async def test_ollama_down_raises_connection_error(tmp_path, monkeypatch):
    # Step 1: store real FAQ chunks (fake embeddings), then point query embedding at a dead port
    knowledge = use_test_setup(monkeypatch, tmp_path)
    write_three_faq_files(knowledge)
    await ingest_faq_documents()
    monkeypatch.setattr("app.services.embedding_service.config.OLLAMA_BASE_URL", "http://127.0.0.1:1")

    # Step 2 and 3: the question cannot be embedded, so the error is our connection error
    with pytest.raises(OllamaConnectionError):
        await retrieve_relevant_chunks("How long does shipping take?")


async def test_outdated_index_is_refused_with_a_reindex_message(tmp_path, monkeypatch):
    # Step 1: a collection built with the old l2 distance (as in Phase B)
    use_test_setup(monkeypatch, tmp_path)
    use_question_vectors(monkeypatch)
    Chroma(
        collection_name="test_faq",
        embedding_function=FakeEmbeddings(size=10),
        persist_directory=str(tmp_path / "chroma"),
        collection_configuration={"hnsw": {"space": "l2"}},
    )

    # Step 2 and 3: retrieval refuses to search it and says how to rebuild
    with pytest.raises(VectorIndexOutdatedError) as error_info:
        await retrieve_relevant_chunks("How long does shipping take?")
    assert "--reindex --confirm" in str(error_info.value)


# Cell 6: Phase 10 Unit 4B — retrieval counters on the metrics bag


async def test_mocked_hybrid_retrieval_puts_counts_on_metrics(tmp_path, monkeypatch):
    from app.observability.ai_metrics import bind_ai_metrics, reset_ai_metrics, snapshot_ai_metrics

    knowledge = use_test_setup(monkeypatch, tmp_path, hybrid=True)
    write_three_faq_files(knowledge)
    use_question_vectors(monkeypatch)
    monkeypatch.setattr("app.services.retrieval_service.config.EMBEDDING_MODEL", "nomic-embed-text")
    await ingest_faq_documents()

    token = bind_ai_metrics("corr-retrieval-4b")
    try:
        matches = await retrieve_relevant_chunks("How long does shipping take?")
        snap = snapshot_ai_metrics()
    finally:
        reset_ai_metrics(token)

    assert matches
    assert snap["rag"]["retrieval_strategy"] == "hybrid"
    assert snap["rag"]["chunks_retrieved"] >= snap["rag"]["chunks_selected"]
    assert snap["rag"]["chunks_selected"] == len(matches)
    assert snap["rag"]["embedding_model"] == "nomic-embed-text"
    assert snap["rag"]["index_status"] == "ok"
    assert "How long does shipping take?" not in str(snap)
    assert "Standard shipping takes 3 to 5 business days." not in str(snap)


async def test_empty_retrieval_puts_zero_counts_on_metrics(tmp_path, monkeypatch):
    from app.observability.ai_metrics import bind_ai_metrics, reset_ai_metrics, snapshot_ai_metrics

    use_test_setup(monkeypatch, tmp_path, hybrid=False)
    use_question_vectors(monkeypatch)
    monkeypatch.setattr("app.services.retrieval_service.config.EMBEDDING_MODEL", "nomic-embed-text")

    token = bind_ai_metrics("corr-retrieval-empty-4b")
    try:
        matches = await retrieve_relevant_chunks("How long does shipping take?")
        snap = snapshot_ai_metrics()
    finally:
        reset_ai_metrics(token)

    assert matches == []
    assert snap["rag"]["retrieval_strategy"] == "vector"
    assert snap["rag"]["chunks_retrieved"] == 0
    assert snap["rag"]["chunks_selected"] == 0
    assert snap["rag"]["embedding_model"] == "nomic-embed-text"

