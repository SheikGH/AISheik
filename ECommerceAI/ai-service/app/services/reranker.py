"""
Rerank retrieved FAQ chunks against the original customer question (Advanced RAG Step 3).

Why rerank?
  Hybrid search returns a shortlist that is usually good, but the best chunk for answering
  is not always first. Reranking scores each candidate against the ORIGINAL question
  (not only the rewritten search query) and reorders before the LLM sees the context.

Modes (RERANK_MODE):
  - simple: keyword overlap + existing retrieval scores (default, no extra model)
  - llm: ask a local Ollama chat model to order the passages

If LLM reranking fails or is unavailable, the simple scorer is used automatically.
No cross-encoder or new heavy packages are required.
"""

# Cell 1: imports
import logging
import re

import httpx
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from ollama import ResponseError

from app import config
from app.observability.ai_metrics import (
    record_rag_rerank,
    record_usage_from_message,
    stage_timer,
)
from app.observability.langsmith_setup import build_langchain_config
from app.services.bm25_search import tokenize_text

logger = logging.getLogger(__name__)

# Allowed mode names (kept as plain strings for beginners)
RERANK_MODE_SIMPLE = "simple"
RERANK_MODE_LLM = "llm"
ALLOWED_RERANK_MODES = {RERANK_MODE_SIMPLE, RERANK_MODE_LLM}


# Cell 2: resolve which mode to use
def resolve_rerank_mode(mode: str | None = None) -> str:
    # Step 1: caller override, else config
    value = (mode if mode is not None else config.RERANK_MODE).strip().lower()

    # Step 2: unknown values fall back to simple (safe default)
    if value not in ALLOWED_RERANK_MODES:
        logger.warning("Unknown RERANK_MODE %r; using simple", value)
        return RERANK_MODE_SIMPLE
    return value


def resolve_rerank_model(model: str | None = None) -> str:
    # Step 1: explicit model wins
    if model and model.strip():
        return model.strip()

    # Step 2: optional dedicated rerank model from config
    if config.RERANK_MODEL:
        return config.RERANK_MODEL

    # Step 3: reuse the chat model (no extra install required)
    return config.OLLAMA_MODEL


# Cell 3: simple relevance score against the ORIGINAL question
# Example: question "standard shipping time", chunk about shipping -> high overlap
def simple_relevance_score(question: str, match: dict) -> float:
    # Step 1: shared content words between the question and the chunk
    question_tokens = set(tokenize_text(question))
    chunk_tokens = set(tokenize_text(match.get("content", "")))
    if question_tokens:
        overlap = len(question_tokens & chunk_tokens) / len(question_tokens)
    else:
        overlap = 0.0

    # Step 2: reuse the retrieval signal already on the match
    vector_score = match.get("vector_score")
    if vector_score is None:
        vector_score = match.get("score", 0.0)
    try:
        vector_value = float(vector_score)
    except (TypeError, ValueError):
        vector_value = 0.0

    # Step 3: blend keyword fit (against the real question) with vector similarity
    #   Why 0.6/0.4: the original question wording matters most at this stage
    return (0.6 * overlap) + (0.4 * max(0.0, min(1.0, vector_value)))


def rerank_with_simple_scorer(question: str, matches: list[dict], top_k: int) -> list[dict]:
    # Step 1: nothing to reorder
    if not matches:
        return []

    # Step 2: score every candidate and keep the original position for stable ties
    scored = []
    for index, match in enumerate(matches):
        updated = dict(match)
        updated["rerank_score"] = round(simple_relevance_score(question, match), 3)
        updated["rerank_method"] = RERANK_MODE_SIMPLE
        scored.append((updated["rerank_score"], index, updated))

    # Step 3: best rerank score first; keep at most top_k for the LLM
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in scored[:top_k]]


# Cell 4: LLM reranker prompt (no { } in the system text — LangChain template slots)
RERANK_SYSTEM_PROMPT = """You rank FAQ passages for an E-Commerce customer question.

You receive the customer question and numbered passages.
Return ONLY a comma-separated list of passage numbers, best first.
Example: 2,1,3
Use each number at most once. Do not explain."""


def create_rerank_model(model_name: str) -> ChatOllama:
    # Step 1: local Ollama chat model; temperature 0 keeps the order stable
    return ChatOllama(
        model=model_name,
        base_url=config.OLLAMA_BASE_URL,
        temperature=0.0,
        client_kwargs={"timeout": config.OLLAMA_TIMEOUT_SECONDS},
    )


def build_rerank_chain(model_name: str):
    # Step 1: system rules + the question and numbered passages
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", RERANK_SYSTEM_PROMPT),
            ("human", "Customer question: {question}\n\nPassages:\n{passages}"),
        ]
    )

    # Step 2: connect prompt -> model (keep AIMessage for actual token usage)
    return prompt | create_rerank_model(model_name)


def format_passages_for_rerank(matches: list[dict]) -> str:
    # Step 1: number each passage starting at 1 (easy for the model to list)
    blocks = []
    for number, match in enumerate(matches, start=1):
        text = (match.get("content") or "").replace("\n", " ").strip()
        # Step 2: keep passages short so the prompt stays small
        if len(text) > 400:
            text = text[:400].rstrip() + "..."
        blocks.append(f"[{number}] {text}")
    return "\n".join(blocks)


def parse_rerank_order(raw: str, candidate_count: int) -> list[int] | None:
    # Step 1: find integers in the model reply
    numbers = [int(value) for value in re.findall(r"\d+", raw or "")]
    if not numbers:
        return None

    # Step 2: keep valid unique 1-based indexes in the order the model gave
    order = []
    seen = set()
    for number in numbers:
        if number < 1 or number > candidate_count:
            continue
        if number in seen:
            continue
        seen.add(number)
        order.append(number)

    # Step 3: require at least one valid index
    if not order:
        return None
    return order


def apply_llm_order(matches: list[dict], order: list[int], top_k: int, method: str) -> list[dict]:
    # Step 1: place ordered matches first
    chosen = []
    used = set()
    for number in order:
        index = number - 1
        updated = dict(matches[index])
        updated["rerank_score"] = round(1.0 - (len(chosen) * 0.01), 3)
        updated["rerank_method"] = method
        chosen.append(updated)
        used.add(index)
        if len(chosen) >= top_k:
            return chosen

    # Step 2: append any leftovers the model skipped, in original order
    for index, match in enumerate(matches):
        if index in used:
            continue
        updated = dict(match)
        updated["rerank_score"] = round(1.0 - (len(chosen) * 0.01), 3)
        updated["rerank_method"] = method
        chosen.append(updated)
        if len(chosen) >= top_k:
            break
    return chosen


# Cell 5: ask Ollama to order passages; return None when the reply is unusable
async def rerank_with_llm(
    question: str,
    matches: list[dict],
    top_k: int,
    *,
    model_name: str,
    conversation_id: str | None = None,
) -> list[dict] | None:
    # Step 1: build the chain and the numbered passage block
    chain = build_rerank_chain(model_name)
    passages = format_passages_for_rerank(matches)
    run_config = build_langchain_config(
        run_name="langchain_rerank",
        conversation_id=conversation_id,
        route="rag",
        tags=["rag", "rerank"],
        extra_metadata={"rerank_model": model_name, "candidate_count": len(matches)},
    )

    # Step 2: call the model and record actual token usage when present
    timed = None
    try:
        with stage_timer("rag_rerank") as timed:
            message = await chain.ainvoke({"question": question, "passages": passages}, config=run_config)
    except (ResponseError, ConnectionError, httpx.HTTPError, TimeoutError, OSError) as error:
        logger.warning("LLM rerank failed; falling back to simple (%s)", error)
        return None
    except Exception as error:
        logger.warning("LLM rerank unexpected error; falling back to simple (%s)", error)
        return None

    if isinstance(message, AIMessage):
        record_usage_from_message(
            message,
            role="rerank",
            model_name=model_name,
            duration_ms=None if timed is None else timed.duration_ms,
        )
        raw = message.content if isinstance(message.content, str) else str(message.content)
    else:
        raw = str(message)

    # Step 3: parse the ordered indexes
    order = parse_rerank_order(raw, len(matches))
    if order is None:
        logger.warning("LLM rerank returned an unusable order %r; falling back to simple", raw)
        return None

    # Step 4: apply the order and cut to top_k
    return apply_llm_order(matches, order, top_k, method=RERANK_MODE_LLM)


# Cell 6: main rerank entry point
# Example: rerank_matches("shipping time", [chunk_b, chunk_a], top_k=2)
#   -> [chunk_a, chunk_b] when chunk_a answers the question better
async def rerank_matches(
    question: str,
    matches: list[dict],
    top_k: int,
    *,
    enabled: bool | None = None,
    mode: str | None = None,
    model: str | None = None,
    conversation_id: str | None = None,
) -> list[dict]:
    # Step 1: feature flag — when off, keep retrieval order and only cut to top_k
    use_rerank = config.RERANK_ENABLED if enabled is None else enabled
    if not matches:
        return []
    if not use_rerank:
        return matches[:top_k]

    # Step 2: choose the mode
    chosen_mode = resolve_rerank_mode(mode)

    # Step 3a: simple local scorer (default)
    if chosen_mode == RERANK_MODE_SIMPLE:
        ranked = rerank_with_simple_scorer(question, matches, top_k)
        record_rag_rerank(mode=chosen_mode, fallback=False)
        return ranked

    # Step 3b: LLM mode with automatic simple fallback
    model_name = resolve_rerank_model(model)
    llm_ranked = await rerank_with_llm(
        question,
        matches,
        top_k,
        model_name=model_name,
        conversation_id=conversation_id,
    )
    if llm_ranked is not None:
        record_rag_rerank(mode=chosen_mode, fallback=False)
        return llm_ranked

    # Step 4: fallback when LLM reranking is unavailable
    ranked = rerank_with_simple_scorer(question, matches, top_k)
    record_rag_rerank(mode=chosen_mode, fallback=True)
    return ranked
