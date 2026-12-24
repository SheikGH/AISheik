"""
BM25 keyword search over stored FAQ chunks (Advanced RAG Step 2).

Why BM25?
  Vector search finds similar meaning ("package arrival" ~ "shipping").
  BM25 finds exact words ("Forgot Password", SKU codes, rare policy terms).
  Hybrid RAG runs both, then fuses the ranked lists.

What this file does:
  1) Turn text into simple word tokens
  2) Build a BM25Okapi index over chunk texts (rank-bm25)
  3) Score a query and return the best chunk ids with BM25 scores

BM25Okapi comes from the small rank-bm25 package. We do not wrap it in our
own class — plain functions keep the notebook style.
"""

# Cell 1: imports
import re

from rank_bm25 import BM25Okapi

# Tiny English stopword list so BM25 does not rank unrelated questions
# just because they share "the", "a", "how", "do", and similar filler words.
BM25_STOPWORDS = {
    "a",
    "an",
    "the",
    "is",
    "are",
    "was",
    "were",
    "be",
    "to",
    "of",
    "and",
    "or",
    "in",
    "on",
    "for",
    "with",
    "how",
    "do",
    "does",
    "did",
    "i",
    "my",
    "me",
    "you",
    "your",
    "it",
    "this",
    "that",
    "as",
    "at",
    "by",
    "from",
    "about",
    "please",
    "can",
    "will",
    "would",
    "could",
    "should",
    "what",
    "which",
    "when",
    "where",
    "who",
    "whom",
    "why",
}


# Cell 2: simple tokenizer
# Why simple words: FAQ English is plain; no stemming library is required for learning.
# Example: "Forgot Password!" -> ["forgot", "password"]
def tokenize_text(text: str) -> list[str]:
    # Step 1: lower-case and keep letters/digits as words
    raw_tokens = re.findall(r"[a-z0-9]+", (text or "").lower())

    # Step 2: drop filler words so "poem about the ocean" does not match FAQ noise
    return [token for token in raw_tokens if token not in BM25_STOPWORDS]


# Cell 3: Reciprocal Rank Fusion (RRF)
# Why RRF: it merges two ranked lists without forcing BM25 scores onto the 0-1 cosine scale.
# Formula per chunk: sum over lists of  1 / (k + rank). Higher is better.
# Example: vector ranks idA at 1, BM25 ranks idA at 2, k=60
#   score = 1/61 + 1/62
def reciprocal_rank_fusion(ranked_id_lists: list[list[str]], rrf_k: int) -> list[tuple[str, float]]:
    # Step 1: refuse a broken fusion constant
    if rrf_k < 1:
        raise ValueError("rrf_k must be at least 1")

    # Step 2: add the RRF contribution from every ranked list
    scores: dict[str, float] = {}
    for ranked_ids in ranked_id_lists:
        for rank, chunk_id in enumerate(ranked_ids, start=1):
            if not chunk_id:
                continue
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)

    # Step 3: best fused score first
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


# Cell 4: rank chunks with BM25
# chunks: [{"chunk_id": "...", "content": "..."}, ...]
# Example output: [("9c1e...", 2.41), ("b71c...", 0.85)]
def rank_chunks_with_bm25(query: str, chunks: list[dict], top_n: int) -> list[tuple[str, float]]:
    # Step 1: nothing to search
    if not chunks or top_n < 1:
        return []

    # Step 2: tokenize the query; empty tokens cannot match anything
    query_tokens = tokenize_text(query)
    if not query_tokens:
        return []

    # Step 3: tokenize every chunk (same rules as the query)
    tokenized_corpus = [tokenize_text(chunk.get("content", "")) for chunk in chunks]

    # Step 4: an all-empty corpus cannot be scored
    if not any(tokenized_corpus):
        return []

    # Step 5: build BM25 over this corpus and score the query
    #   BM25Okapi is from rank-bm25; get_scores returns one float per chunk
    bm25 = BM25Okapi(tokenized_corpus)
    raw_scores = bm25.get_scores(query_tokens)

    # Step 6: keep chunks that share words with the query, best first.
    #   Why the overlap fallback: on tiny corpora (for example 2 FAQ files), rank-bm25
    #   IDF can become 0 even when words match. Counting shared tokens keeps keyword
    #   search useful for the learning FAQ set and still prefers real BM25 scores when
    #   they are positive.
    scored = []
    query_token_set = set(query_tokens)
    for chunk, tokens, score in zip(chunks, tokenized_corpus, raw_scores):
        value = float(score)
        if value <= 0.0:
            overlap = len(query_token_set.intersection(tokens))
            if overlap == 0:
                continue
            value = float(overlap)
        chunk_id = chunk.get("chunk_id") or ""
        if not chunk_id:
            continue
        scored.append((chunk_id, value))

    scored.sort(key=lambda item: item[1], reverse=True)

    # Step 7: return at most top_n
    return scored[:top_n]
