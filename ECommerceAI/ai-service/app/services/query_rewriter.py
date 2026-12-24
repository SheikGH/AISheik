"""
Rewrite a customer question into a better FAQ search query (Advanced RAG Step 2).

Why rewrite?
  Customers type chatty questions ("hey, how long will my package take to arrive??").
  FAQ files use short policy wording ("Standard shipping takes 3 to 5 business days").
  A short search-focused query often retrieves the right chunk more reliably.

What this file does:
  1) Ask the local Ollama chat model to rewrite the question
  2) Clean the rewrite (one line, no quotes)
  3) On any failure or empty rewrite, return the original question unchanged

Rewriting is optional (QUERY_REWRITE_ENABLED). Retrieval must still work when
Ollama rewrite fails — the original wording is always a safe fallback.
"""

# Cell 1: imports
import logging

import httpx
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from ollama import ResponseError

from app import config
from app.observability.ai_metrics import record_usage_from_message, stage_timer
from app.observability.langsmith_setup import build_langchain_config

logger = logging.getLogger(__name__)


# Cell 2: rewrite rules (no { } braces — LangChain treats those as template slots)
REWRITE_SYSTEM_PROMPT = """You rewrite customer questions into short search queries for an E-Commerce FAQ database.

Rules:
- Return only the search query text.
- Keep important policy words (shipping, refund, password, payment, return, order, track).
- Remove greetings, thanks, and filler words.
- Do not answer the question.
- Do not add facts that are not in the question.
- One short line. No quotes. No explanation."""


# Cell 3: build the rewrite chain (prompt -> local chat model -> plain text)
def create_rewrite_model() -> ChatOllama:
    # Step 1: reuse the chat model; temperature 0 keeps rewrites stable
    return ChatOllama(
        model=config.OLLAMA_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=0.0,
        client_kwargs={"timeout": config.OLLAMA_TIMEOUT_SECONDS},
    )


def build_rewrite_chain():
    # Step 1: system rules + the raw customer question
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", REWRITE_SYSTEM_PROMPT),
            ("human", "Customer question: {question}"),
        ]
    )

    # Step 2: connect prompt -> model (keep AIMessage for actual token usage)
    return prompt | create_rewrite_model()


# Cell 4: clean one rewrite into a single usable search line
# Example: '  "standard shipping time"  ' -> "standard shipping time"
def clean_rewritten_query(text: str) -> str:
    # Step 1: blank replies are useless
    stripped = (text or "").strip()
    if not stripped:
        return ""

    # Step 2: keep the first line only (models sometimes add a second note)
    first_line = stripped.splitlines()[0].strip()

    # Step 3: strip wrapping quotes the model may add
    if len(first_line) >= 2 and first_line[0] == first_line[-1] and first_line[0] in {'"', "'"}:
        first_line = first_line[1:-1].strip()

    return first_line


# Cell 5: rewrite one question, or return the original on any problem
# Example: "hey, how long will my package take??" -> "standard shipping delivery time"
async def rewrite_query_for_retrieval(
    question: str,
    *,
    conversation_id: str | None = None,
    enabled: bool | None = None,
) -> str:
    # Step 1: respect the feature flag (caller override wins over config)
    use_rewrite = config.QUERY_REWRITE_ENABLED if enabled is None else enabled
    original = question.strip()
    if not use_rewrite:
        return original

    # Step 2: build the chain and LangSmith run config (tracing stays optional)
    chain = build_rewrite_chain()
    run_config = build_langchain_config(
        run_name="langchain_query_rewrite",
        conversation_id=conversation_id,
        route="rag",
        tags=["rag", "query-rewrite"],
    )

    # Step 3: ask Ollama; any failure falls back to the original question
    timed = None
    try:
        with stage_timer("rag_rewrite") as timed:
            message = await chain.ainvoke({"question": original}, config=run_config)
    except (ResponseError, ConnectionError, httpx.HTTPError, TimeoutError, OSError) as error:
        logger.warning("Query rewrite failed; using original question (%s)", error)
        return original
    except Exception as error:
        logger.warning("Query rewrite unexpected error; using original question (%s)", error)
        return original

    # Step 4: record actual usage when present; empty rewrite falls back to original
    if isinstance(message, AIMessage):
        record_usage_from_message(
            message,
            role="rewrite",
            model_name=config.OLLAMA_MODEL,
            duration_ms=None if timed is None else timed.duration_ms,
        )
        raw = message.content if isinstance(message.content, str) else str(message.content)
    else:
        raw = str(message)
    rewritten = clean_rewritten_query(raw)
    if not rewritten:
        return original

    # Step 5: return the search-friendly query
    return rewritten
