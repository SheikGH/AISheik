"""
Find the FAQ chunks that match a customer question (RAG Phase C + Advanced Steps 2-3).

Baseline path (hybrid off):
  1) Embed the question
  2) Ask Chroma for the closest chunks
  3) Drop chunks below RETRIEVAL_MIN_SCORE
  4) Optionally rerank against the original question, then keep top_k

Advanced path (default):
  1) Optionally rewrite the question into a short search query
  2) Vector search (meaning) over a candidate pool, with optional metadata filters
  3) BM25 keyword search (exact words) over the same filtered corpus
  4) Fuse the two ranked lists with Reciprocal Rank Fusion (RRF)
  5) Keep chunks that are relevant enough (rerank candidate pool)
  6) Rerank against the ORIGINAL question and keep the best top_k for the LLM
  7) Preserve chunk ids and source metadata on every match

If nothing is similar enough, the list is empty. The chat layer must then say
the answer was not found in the knowledge documents, instead of guessing.
"""

# Cell 1: imports
import asyncio

from langchain_core.documents import Document

from app import config
from app.observability.ai_metrics import record_rag_retrieval, stage_timer
from app.services.bm25_search import rank_chunks_with_bm25, reciprocal_rank_fusion
from app.services.embedding_service import embed_question
from app.services.query_rewriter import rewrite_query_for_retrieval
from app.services.reranker import rerank_matches
from app.services.vector_store import load_stored_chunks, search_chunks_by_vector


# Cell 2: check the customer's question
# Example: "  How do I reset my password?  " -> "How do I reset my password?"
def clean_question(question: str) -> str:
    # Step 1: remove spaces at both ends
    cleaned = question.strip()

    # Step 2: an empty question has nothing to search for
    if not cleaned:
        raise ValueError("Question must not be empty")
    return cleaned


# Cell 3: how many matches to keep
def resolve_top_k(top_k: int | None) -> int:
    # Step 1: use the caller's value, or the default from config (RETRIEVAL_TOP_K, normally 4)
    value = config.RETRIEVAL_TOP_K if top_k is None else top_k

    # Step 2: keeping zero matches would make retrieval pointless
    if value < 1:
        raise ValueError("top_k must be at least 1")
    return value


# Cell 4: candidate pool size (must be at least top_k)
def resolve_candidate_pool(top_k: int, candidate_pool: int | None = None) -> int:
    # Step 1: config default or caller override
    value = config.RETRIEVAL_CANDIDATE_POOL if candidate_pool is None else candidate_pool

    # Step 2: pool smaller than top_k cannot fill top_k after fusion
    if value < top_k:
        return top_k
    return value


# Cell 4b: how many matches to keep before the final rerank cut
def resolve_rerank_candidate_count(
    top_k: int,
    rerank_candidates: int | None = None,
    *,
    enabled: bool | None = None,
) -> int:
    # Step 1: when reranking is off, the final list length is just top_k
    rerank_on = config.RERANK_ENABLED if enabled is None else enabled
    if not rerank_on and rerank_candidates is None:
        return top_k

    # Step 2: config default or caller override
    value = config.RERANK_CANDIDATES if rerank_candidates is None else rerank_candidates

    # Step 3: never fetch fewer candidates than the final top_k
    if value < top_k:
        return top_k
    return value


# Cell 5: merge FAQ guardrail + env default + per-request filter
# Shared FAQ corpus only (Phase 4). Request keys win when both set the same field.
FAQ_DOCUMENT_TYPE_FILTER = {"document_type": "faq"}


def _chroma_where_from_equality_map(equality_map: dict) -> dict:
    """
    Chroma accepts one top-level operator. A single equality is fine as {field: value}.
    Multiple equalities must be wrapped as {"$and": [{field: value}, ...]}.
    """
    # Step 1: keep only non-empty keys
    items = [(str(key), value) for key, value in equality_map.items() if str(key).strip()]
    if not items:
        return {}
    # Step 2: one field -> simple equality dict
    if len(items) == 1:
        key, value = items[0]
        return {key: value}
    # Step 3: many fields -> $and list of single-field equalities
    return {"$and": [{key: value} for key, value in items]}


def resolve_metadata_filter(metadata_filter: dict | None = None) -> dict | None:
    # Step 1: always start from the shared-FAQ document_type guardrail
    merged = dict(FAQ_DOCUMENT_TYPE_FILTER)

    # Step 2: overlay the optional config default (may add more constraints)
    if config.RETRIEVAL_METADATA_FILTER:
        # Why flatten only simple maps: env filter is documented as a JSON object of equalities
        for key, value in config.RETRIEVAL_METADATA_FILTER.items():
            if str(key).startswith("$"):
                continue
            merged[key] = value

    # Step 3: overlay the caller's filter last (caller may already pass a Chroma $and)
    if metadata_filter:
        if any(str(key).startswith("$") for key in metadata_filter.keys()):
            # Rare advanced caller shape: keep as-is but still require FAQ via $and merge
            return {"$and": [FAQ_DOCUMENT_TYPE_FILTER, metadata_filter]}
        merged.update(metadata_filter)

    # Step 4: convert to a Chroma-safe where clause
    return _chroma_where_from_equality_map(merged) or None


# Cell 6: one match as a plain dictionary (this is what the API will return)
# Example output: {"content": "...", "source": "shipping-faq.md", "source_path": "faq/shipping-faq.md",
#                  "score": 0.82, "chunk_id": "9c1e...", "vector_score": 0.82, "bm25_score": 1.4}
def match_from_chunk(
    *,
    content: str,
    metadata: dict,
    score: float,
    chunk_id: str = "",
    vector_score: float | None = None,
    bm25_score: float | None = None,
    retrieval_query: str | None = None,
) -> dict:
    # Step 1: required source fields always come from stored metadata (never invented)
    match = {
        "content": content,
        "source": metadata["source"],
        "source_path": metadata["source_path"],
        "document_type": metadata["document_type"],
        "chunk_index": metadata["chunk_index"],
        "score": round(float(score), 3),
        "chunk_id": chunk_id,
    }

    # Step 2: optional Advanced RAG debug fields (safe for older callers to ignore)
    if vector_score is not None:
        match["vector_score"] = round(float(vector_score), 3)
    if bm25_score is not None:
        match["bm25_score"] = round(float(bm25_score), 3)
    if retrieval_query is not None:
        match["retrieval_query"] = retrieval_query
    return match


def match_from_pair(document: Document, score: float, chunk_id: str = "") -> dict:
    # Step 1: reuse the shared builder (baseline path has no BM25 fields)
    return match_from_chunk(
        content=document.page_content,
        metadata=document.metadata,
        score=score,
        chunk_id=chunk_id,
    )


# Cell 7: keep only relevant matches, best first, at most top_k (baseline helper)
def keep_relevant_matches(
    pairs: list[tuple[Document, float]] | list[tuple[Document, float, str]],
    top_k: int,
    min_score: float | None = None,
) -> list[dict]:
    # Step 1: the threshold comes from config unless a caller overrides it
    threshold = config.RETRIEVAL_MIN_SCORE if min_score is None else min_score

    # Step 2: keep chunks at or above the threshold.
    #   "not (score >= threshold)" also drops NaN scores, which are not a real match
    matches = []
    for item in pairs:
        if len(item) == 3:
            document, score, chunk_id = item
        else:
            document, score = item
            chunk_id = ""
        if not (score >= threshold):
            continue
        matches.append(match_from_pair(document, score, chunk_id))

    # Step 3: best score first, then keep only top_k
    matches.sort(key=lambda match: match["score"], reverse=True)
    return matches[:top_k]


# Cell 8: decide if a fused candidate is relevant enough to keep
# Why: RRF scores are not 0-1 cosine. Live validation showed that "any BM25 > 0"
#   revived weak vector neighbors (shipping/payments noise). Rescue is now stricter:
#   - vector similarity at or above min_score (meaning match), OR
#   - strong BM25 when there is no vector hit, OR
#   - strong BM25 plus a near-miss vector score (just under the cosine floor)
def is_relevant_hybrid_candidate(
    *,
    vector_score: float | None,
    bm25_score: float | None,
    min_score: float,
) -> bool:
    # Step 1: a strong enough vector hit always counts
    if vector_score is not None and vector_score >= min_score:
        return True

    # Step 2: keyword rescue needs a strong BM25 score (not a tiny stopword leftover)
    if bm25_score is None or bm25_score < config.BM25_RESCUE_MIN_SCORE:
        return False

    # Step 3: pure keyword hit (never seen by vector search in this query)
    if vector_score is None:
        return True

    # Step 4: near-miss vector + strong BM25 (exact terms almost made the cosine cut)
    near_miss_floor = min_score - config.BM25_RESCUE_VECTOR_NEAR_MISS
    return vector_score >= near_miss_floor


# Cell 9: baseline vector-only retrieval (used when hybrid is disabled)
async def retrieve_vector_only(
    search_query: str,
    result_limit: int,
    min_score: float,
    metadata_filter: dict | None,
) -> list[dict]:
    # Step 1: embed the search query
    vector = await embed_question(search_query)

    # Step 2: ask Chroma for the closest chunks (may be larger than final top_k for rerank)
    pairs = await search_chunks_by_vector(vector, result_limit, metadata_filter=metadata_filter)

    # Step 3: drop weak matches and return the rest
    return keep_relevant_matches(pairs, result_limit, min_score=min_score)


# Cell 10: Advanced hybrid retrieval (vector + BM25 + RRF)
async def retrieve_hybrid(
    original_question: str,
    search_query: str,
    result_limit: int,
    min_score: float,
    metadata_filter: dict | None,
    candidate_pool: int,
) -> list[dict]:
    # Step 1: load the filtered corpus once (ids + text + metadata) for BM25.
    #   why to_thread: Chroma get() is blocking; keep the event loop free for other chats.
    #   Each call opens its own collection handle inside the worker thread (no shared mutable cursor).
    corpus = await asyncio.to_thread(load_stored_chunks, metadata_filter)
    if not corpus:
        return []
    by_id = {chunk["chunk_id"]: chunk for chunk in corpus}

    # Step 2: vector search over a larger candidate pool
    vector = await embed_question(search_query)
    vector_pool = min(candidate_pool, max(len(corpus), result_limit))
    vector_pairs = await search_chunks_by_vector(
        vector,
        vector_pool,
        metadata_filter=metadata_filter,
    )
    vector_scores = {chunk_id: score for _document, score, chunk_id in vector_pairs}
    vector_ranked_ids = [chunk_id for _document, _score, chunk_id in vector_pairs]

    # Step 3: BM25 keyword ranking over the same corpus
    bm25_pool = config.BM25_CANDIDATE_POOL if config.BM25_CANDIDATE_POOL >= 1 else candidate_pool
    bm25_ranked = rank_chunks_with_bm25(search_query, corpus, top_n=bm25_pool)
    bm25_scores = {chunk_id: score for chunk_id, score in bm25_ranked}
    bm25_ranked_ids = [chunk_id for chunk_id, _score in bm25_ranked]

    # Step 4: fuse the two ranked id lists with Reciprocal Rank Fusion
    fused = reciprocal_rank_fusion([vector_ranked_ids, bm25_ranked_ids], rrf_k=config.RRF_K)

    # Step 5: walk fused order, keep relevant candidates, stop at result_limit (pre-rerank)
    matches = []
    for chunk_id, _rrf_score in fused:
        chunk = by_id.get(chunk_id)
        if not chunk:
            continue

        vector_score = vector_scores.get(chunk_id)
        bm25_score = bm25_scores.get(chunk_id)
        if not is_relevant_hybrid_candidate(
            vector_score=vector_score,
            bm25_score=bm25_score,
            min_score=min_score,
        ):
            continue

        # Display score: prefer cosine similarity when present; else a small BM25-derived score
        if vector_score is not None:
            display_score = vector_score
        else:
            display_score = min(0.999, 0.55 + (0.01 * (bm25_score or 0.0)))

        matches.append(
            match_from_chunk(
                content=chunk["content"],
                metadata=chunk,
                score=display_score,
                chunk_id=chunk_id,
                vector_score=vector_score,
                bm25_score=bm25_score,
                retrieval_query=search_query if search_query != original_question else None,
            )
        )
        if len(matches) >= result_limit:
            break

    # Step 6: return the shortlist (best-first from RRF; rerank may reorder next)
    return matches


# Cell 11: the main retrieval call
# Example output: [{"source_path": "faq/shipping-faq.md", "score": 0.82, "chunk_id": "...", ...}]
async def retrieve_relevant_chunks(
    question: str,
    top_k: int | None = None,
    *,
    min_score: float | None = None,
    metadata_filter: dict | None = None,
    rewrite_query: bool | None = None,
    use_hybrid: bool | None = None,
    use_rerank: bool | None = None,
    candidate_pool: int | None = None,
    rerank_candidates: int | None = None,
    conversation_id: str | None = None,
) -> list[dict]:
    with stage_timer("rag_retrieve"):
        # Step 1: check the question and resolve common settings
        cleaned = clean_question(question)
        limit = resolve_top_k(top_k)
        threshold = config.RETRIEVAL_MIN_SCORE if min_score is None else min_score
        where = resolve_metadata_filter(metadata_filter)
        hybrid_on = config.HYBRID_RETRIEVAL_ENABLED if use_hybrid is None else use_hybrid
        pre_rerank_limit = resolve_rerank_candidate_count(
            limit,
            rerank_candidates,
            enabled=use_rerank,
        )

        # Step 2: optionally rewrite into a better search query (fallback = original)
        search_query = await rewrite_query_for_retrieval(
            cleaned,
            conversation_id=conversation_id,
            enabled=rewrite_query,
        )

        # Step 3a: baseline vector-only path (feature flag or caller override)
        strategy = "hybrid" if hybrid_on else "vector"
        if not hybrid_on:
            matches = await retrieve_vector_only(search_query, pre_rerank_limit, threshold, where)
            if search_query != cleaned:
                for match in matches:
                    match["retrieval_query"] = search_query
        else:
            # Step 3b: Advanced hybrid path — keep a wider shortlist for reranking
            pool = resolve_candidate_pool(pre_rerank_limit, candidate_pool)
            matches = await retrieve_hybrid(
                original_question=cleaned,
                search_query=search_query,
                result_limit=pre_rerank_limit,
                min_score=threshold,
                metadata_filter=where,
                candidate_pool=pool,
            )

        # Step 4: rerank against the ORIGINAL customer question, then keep final top_k
        selected = await rerank_matches(
            cleaned,
            matches,
            limit,
            enabled=use_rerank,
            conversation_id=conversation_id,
        )
        # Counts only — never store chunk text or the question on the metrics bag
        record_rag_retrieval(
            strategy=strategy,
            chunks_retrieved=len(matches),
            chunks_selected=len(selected),
            embedding_model=config.EMBEDDING_MODEL,
            index_status="ok",
        )
        return selected
