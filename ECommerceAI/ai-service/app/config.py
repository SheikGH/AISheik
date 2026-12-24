"""
Simple settings — read like a notebook cell.

1) Load .env
2) Read values with os.getenv
3) Use defaults when a value is missing
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv

# Cell 1: load local .env file (if present)
load_dotenv()

# Cell 2: AI service
# Why 127.0.0.1 by default: the AI service is internal; ASP.NET Core on the same host proxies to it.
# Use an internal container network DNS in multi-host deployments — never expose port 8001 publicly.
AI_SERVICE_HOST = os.getenv("AI_SERVICE_HOST", "127.0.0.1")
AI_SERVICE_PORT = int(os.getenv("AI_SERVICE_PORT", "8001"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# Cell 3: Ollama
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
# A blank value keeps the baseline chat model. It does not select a different model.
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "").strip() or "llama3.2:3b"
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "60"))
OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.7"))
# Phase 10 Unit 5B — generation budgets for answer-producing ChatOllama calls.
# num_predict: max new tokens to generate (Ollama stops at this cap). 0 disables the override.
OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "1024"))
# num_ctx: optional context window override. 0 / blank means leave Ollama's model default.
_ollama_num_ctx_raw = os.getenv("OLLAMA_NUM_CTX", "").strip()
OLLAMA_NUM_CTX = int(_ollama_num_ctx_raw) if _ollama_num_ctx_raw else 0
# Phase 10 Unit 5C — max concurrent chat turns holding an Ollama slot in this process.
# Why 2: matches the MCP default; set 1 on weaker single-GPU hosts.
OLLAMA_MAX_INFLIGHT = int(os.getenv("OLLAMA_MAX_INFLIGHT", "2"))

# Cell 3b: total chat deadline (Phase 8 Unit 4)
# Why 90: stays under the ASP.NET BFF 120s proxy timeout with slack for network.
# Why cleanup reserve: cancel/timeout must still have time to roll back the unanswered HumanMessage.
CHAT_DEADLINE_SECONDS = float(os.getenv("CHAT_DEADLINE_SECONDS", "90"))
CHAT_CLEANUP_RESERVE_SECONDS = float(os.getenv("CHAT_CLEANUP_RESERVE_SECONDS", "5"))

# Optional lightweight dependency cooldown (deferred Phase 8 item; default OFF).
DEPENDENCY_COOLDOWN_ENABLED = os.getenv("DEPENDENCY_COOLDOWN_ENABLED", "false").strip().lower() in {
    "1",
    "true",
    "yes",
}
DEPENDENCY_COOLDOWN_SECONDS = float(os.getenv("DEPENDENCY_COOLDOWN_SECONDS", "30"))
DEPENDENCY_COOLDOWN_FAILURE_THRESHOLD = int(os.getenv("DEPENDENCY_COOLDOWN_FAILURE_THRESHOLD", "3"))

# Cell 4: chat history
# Why: the client sends the whole history each time, so we cap it to keep prompts small and fast
MAX_CONVERSATION_HISTORY = int(os.getenv("MAX_CONVERSATION_HISTORY", "40"))
# Why a char budget: count trim alone still allows many huge 8000-char history items
MAX_CONVERSATION_HISTORY_CHARS = int(os.getenv("MAX_CONVERSATION_HISTORY_CHARS", "48000"))

# Cell 5: FAQ knowledge files (RAG Phase A)
# Why: a relative path is counted from the repo root, not from whichever folder you started Python in
_REPO_ROOT = Path(__file__).resolve().parents[2]
_knowledge_setting = os.getenv("KNOWLEDGE_DIR", "ai-resources")
_knowledge_path = Path(_knowledge_setting)
if not _knowledge_path.is_absolute():
    _knowledge_path = _REPO_ROOT / _knowledge_path
KNOWLEDGE_DIR = _knowledge_path.resolve()

# Cell 6: how FAQ text is split before it is embedded
# Chunk size is the maximum characters in one piece.
# Chunk overlap is how many characters are repeated at the start of the next piece.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

# Cell 7: embeddings (RAG Phase B)
# Why a separate model: nomic-embed-text turns text into vectors for search.
# The chat model (OLLAMA_MODEL) only writes answers and must not be used here.
# A blank value keeps nomic-embed-text. Do not point this at the chat model.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "").strip() or "nomic-embed-text"

# Cell 8: ChromaDB, the persistent vector database (RAG Phase B)
# Why a folder: the chunks and vectors survive a restart. Relative paths start at ai-service/.
_AI_SERVICE_ROOT = Path(__file__).resolve().parents[1]
_chroma_setting = os.getenv("CHROMA_DIR", "data/chroma")
_chroma_path = Path(_chroma_setting)
if not _chroma_path.is_absolute():
    _chroma_path = _AI_SERVICE_ROOT / _chroma_path
CHROMA_DIR = _chroma_path.resolve()
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "ecommerce_faq")

# Cell 9: retrieval (RAG Phase C)
# Why top_k: how many of the best matching chunks we keep for one question
# Why min score: cosine similarity from 0 to 1. Chunks below it are "not relevant" and are dropped,
#   so an unrelated question gets no sources instead of random ones.
#   0.55 was chosen from a 20-question test on this FAQ set (see rag-basics.md). Retune with
#   python -m scripts.try_retrieval --all-scores "your question" when the knowledge base changes.
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "4"))
RETRIEVAL_MIN_SCORE = float(os.getenv("RETRIEVAL_MIN_SCORE", "0.55"))

# Cell 9b: Advanced RAG retrieval (Step 2)
# Why candidate pool: fetch more than top_k so BM25 and vector lists can be fused before cutting.
# Why rewrite: customers ask in chatty language; a short search query often matches FAQ wording better.
# Why hybrid: vector search finds meaning; BM25 finds exact words (order numbers, product names, rare terms).
# Why RRF_K=60: standard Reciprocal Rank Fusion constant from the original RRF paper.
QUERY_REWRITE_ENABLED = os.getenv("QUERY_REWRITE_ENABLED", "true").strip().lower() in {"1", "true", "yes"}
HYBRID_RETRIEVAL_ENABLED = os.getenv("HYBRID_RETRIEVAL_ENABLED", "true").strip().lower() in {"1", "true", "yes"}
RETRIEVAL_CANDIDATE_POOL = int(os.getenv("RETRIEVAL_CANDIDATE_POOL", "20"))
BM25_CANDIDATE_POOL = int(os.getenv("BM25_CANDIDATE_POOL", "20"))
RRF_K = int(os.getenv("RRF_K", "60"))
# Why BM25 rescue min: live tests showed weak BM25 hits (about 0.8-1.0) pulling unrelated FAQ
#   files into the shortlist. Strong keyword matches (Forgot Password) scored about 3+.
# Why near-miss delta: a chunk just under the cosine threshold can still be kept if BM25 is strong.
BM25_RESCUE_MIN_SCORE = float(os.getenv("BM25_RESCUE_MIN_SCORE", "2.0"))
BM25_RESCUE_VECTOR_NEAR_MISS = float(os.getenv("BM25_RESCUE_VECTOR_NEAR_MISS", "0.05"))
# Optional default metadata filter for every search (JSON object string), e.g. {"document_type":"faq"}
# Leave empty for no default filter. Callers can still pass a per-request filter.
_RETRIEVAL_METADATA_FILTER_RAW = os.getenv("RETRIEVAL_METADATA_FILTER", "").strip()
RETRIEVAL_METADATA_FILTER: dict | None = None
if _RETRIEVAL_METADATA_FILTER_RAW:
    try:
        parsed_filter = json.loads(_RETRIEVAL_METADATA_FILTER_RAW)
    except json.JSONDecodeError as error:
        raise ValueError(
            "RETRIEVAL_METADATA_FILTER must be empty or a JSON object, "
            'for example {"document_type":"faq"}'
        ) from error
    if not isinstance(parsed_filter, dict):
        raise ValueError("RETRIEVAL_METADATA_FILTER must be a JSON object")
    RETRIEVAL_METADATA_FILTER = parsed_filter

# Cell 9c: Advanced RAG reranking (Step 3)
# Why rerank: hybrid search builds a shortlist; reranking reorders that shortlist against the
#   ORIGINAL customer question so the LLM gets the most useful chunks first.
# Why simple default: no extra model install; keyword overlap + retrieval scores is enough to learn.
# Why optional llm mode: a local Ollama chat model can reorder passages; on failure we fall back.
RERANK_ENABLED = os.getenv("RERANK_ENABLED", "true").strip().lower() in {"1", "true", "yes"}
RERANK_MODE = os.getenv("RERANK_MODE", "simple").strip().lower() or "simple"
RERANK_MODEL = os.getenv("RERANK_MODEL", "").strip()
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "10"))

# Cell 10: grounded answers from the FAQ (RAG Phase D)
# Why a low temperature: an answer about shipping or refunds should repeat the FAQ wording,
#   not get creative. The chat model keeps its own, higher OLLAMA_TEMPERATURE.
RAG_TEMPERATURE = float(os.getenv("RAG_TEMPERATURE", "0.2"))

# Cell 11: internal AI JWT (ASP.NET Core → this service)
# Why a dedicated key: browser access tokens must not be accepted by the AI service.
# ASP.NET mints short-lived tokens with token_use=ai_internal after validating the user JWT.
INTERNAL_AI_JWT_ISSUER = os.getenv("INTERNAL_AI_JWT_ISSUER", "ECommerceAI.Backend").strip()
INTERNAL_AI_JWT_AUDIENCE = os.getenv("INTERNAL_AI_JWT_AUDIENCE", "ECommerceAI.AiService").strip()
INTERNAL_AI_JWT_KEY = os.getenv("INTERNAL_AI_JWT_KEY", "").strip()
INTERNAL_AI_JWT_ALGORITHM = os.getenv("INTERNAL_AI_JWT_ALGORITHM", "HS256").strip() or "HS256"

# Cell 11b: ASP.NET backend (for ai-service-bound order tools → /api/ai-internal/*)
BACKEND_API_BASE_URL = os.getenv("BACKEND_API_BASE_URL", "http://localhost:5006").strip().rstrip("/")
BACKEND_API_TIMEOUT_SECONDS = float(os.getenv("BACKEND_API_TIMEOUT_SECONDS", "15"))

# Cell 12: MCP client settings (MCP Phase E)
# Why a separate folder: mcp-server/ is a standalone Python project spawned over stdio.
MCP_ENABLED = os.getenv("MCP_ENABLED", "true").strip().lower() in {"1", "true", "yes"}
_mcp_dir_setting = os.getenv("MCP_SERVER_DIR", "mcp-server")
_mcp_dir_path = Path(_mcp_dir_setting)
if not _mcp_dir_path.is_absolute():
    _mcp_dir_path = _REPO_ROOT / _mcp_dir_path
MCP_SERVER_DIR = _mcp_dir_path.resolve()
MCP_SERVER_PYTHON = os.getenv("MCP_SERVER_PYTHON", "").strip()
MCP_TIMEOUT_SECONDS = float(os.getenv("MCP_TIMEOUT_SECONDS", "20"))
MCP_MAX_TOOL_ROUNDS = int(os.getenv("MCP_MAX_TOOL_ROUNDS", "2"))
MCP_TEMPERATURE = float(os.getenv("MCP_TEMPERATURE", "0.1"))
# Why 2: local stdio MCP spawns a subprocess; unbound parallel chats exhaust CPU/RAM.
MCP_MAX_INFLIGHT = int(os.getenv("MCP_MAX_INFLIGHT", "2"))
# Soft cap on per-thread checkpoint lock entries kept after release (prevents unbounded growth).
CHECKPOINT_THREAD_LOCK_CACHE_SIZE = int(os.getenv("CHECKPOINT_THREAD_LOCK_CACHE_SIZE", "256"))

# Cell 13: LangGraph workflow settings (Phase B+)
# Why low router temperature (0.0): routing decisions should be deterministic and predictable.
LANGGRAPH_LLM_ROUTING = os.getenv("LANGGRAPH_LLM_ROUTING", "true").strip().lower() in {"1", "true", "yes"}
LANGGRAPH_ROUTER_TEMPERATURE = float(os.getenv("LANGGRAPH_ROUTER_TEMPERATURE", "0.0"))
# Why a separate router model: the router only picks a route, so it can use a different model than the chat answers.
# qwen2.5:7b routed 97% correctly in the live test (llama3.2:3b: 74%), see docs/router-eval-*.md.
LANGGRAPH_ROUTER_MODEL = os.getenv("LANGGRAPH_ROUTER_MODEL", "").strip() or "qwen2.5:7b"

# Cell 13a: Phase 9 Unit 2 — agent planning (structured plans only; no tool execution here)
AGENT_PLANNING_ENABLED = os.getenv("AGENT_PLANNING_ENABLED", "true").strip().lower() in {
    "1",
    "true",
    "yes",
}
AGENT_PLAN_MAX_TASKS = int(os.getenv("AGENT_PLAN_MAX_TASKS", "8"))
AGENT_PLANNER_TEMPERATURE = float(os.getenv("AGENT_PLANNER_TEMPERATURE", "0.0"))
# Default to the router model so planning stays deterministic and separate from chat answers.
AGENT_PLANNER_MODEL = os.getenv("AGENT_PLANNER_MODEL", "").strip() or LANGGRAPH_ROUTER_MODEL
# Phase 9 Unit 3 — plan-constrained tool execution (default off preserves Unit 2 plan-only behavior)
AGENT_TOOL_EXECUTION_ENABLED = os.getenv("AGENT_TOOL_EXECUTION_ENABLED", "false").strip().lower() in {
    "1",
    "true",
    "yes",
}
AGENT_MAX_TOOL_CALLS = int(os.getenv("AGENT_MAX_TOOL_CALLS", "6"))
# Phase 9 Unit 4 — max ready-queue steps per agent turn (tool + non-tool tasks)
AGENT_MAX_WORKFLOW_STEPS = int(os.getenv("AGENT_MAX_WORKFLOW_STEPS", "12"))
# Phase 9 Unit 5 — Human-in-the-Loop for consequential simulated actions (default off)
AGENT_HITL_ENABLED = os.getenv("AGENT_HITL_ENABLED", "false").strip().lower() in {
    "1",
    "true",
    "yes",
}
AGENT_APPROVAL_EXPIRY_MINUTES = int(os.getenv("AGENT_APPROVAL_EXPIRY_MINUTES", "30"))
# Phase 9 follow-on — after HITL approve, call ASP.NET cancel (default off = simulated only)
AGENT_LIVE_WRITES_ENABLED = os.getenv("AGENT_LIVE_WRITES_ENABLED", "false").strip().lower() in {
    "1",
    "true",
    "yes",
}

# Cell 13b: LangGraph durable checkpointer (Hardening Phase 4 + multi-instance Step A)
# memory = process-local InMemorySaver (tests / rollback).
# sqlite = AsyncSqliteSaver file under ai-service/ (default local learning).
# postgres = AsyncPostgresSaver pool (opt-in multi-instance; requires URI).
LANGGRAPH_CHECKPOINT_BACKEND = (
    os.getenv("LANGGRAPH_CHECKPOINT_BACKEND", "sqlite").strip().lower() or "sqlite"
)
_checkpoint_sqlite_setting = os.getenv(
    "LANGGRAPH_CHECKPOINT_SQLITE_PATH", "data/checkpoints/langgraph.sqlite"
).strip()
_checkpoint_sqlite_path = Path(_checkpoint_sqlite_setting) if _checkpoint_sqlite_setting else None
if _checkpoint_sqlite_path is not None and not _checkpoint_sqlite_path.is_absolute():
    _checkpoint_sqlite_path = _AI_SERVICE_ROOT / _checkpoint_sqlite_path
LANGGRAPH_CHECKPOINT_SQLITE_PATH = (
    _checkpoint_sqlite_path.resolve() if _checkpoint_sqlite_path is not None else None
)
# Never log this URI — may contain credentials. Empty unless backend=postgres.
LANGGRAPH_CHECKPOINT_POSTGRES_URI = os.getenv("LANGGRAPH_CHECKPOINT_POSTGRES_URI", "").strip()
LANGGRAPH_CHECKPOINT_POSTGRES_POOL_SIZE = int(
    os.getenv("LANGGRAPH_CHECKPOINT_POSTGRES_POOL_SIZE", "10")
)
# Restrict checkpoint msgpack deserialization (langgraph-checkpoint security guidance).
LANGGRAPH_STRICT_MSGPACK = os.getenv("LANGGRAPH_STRICT_MSGPACK", "true").strip().lower() in {
    "1",
    "true",
    "yes",
}
if LANGGRAPH_STRICT_MSGPACK:
    os.environ["LANGGRAPH_STRICT_MSGPACK"] = "true"
elif "LANGGRAPH_STRICT_MSGPACK" not in os.environ:
    os.environ["LANGGRAPH_STRICT_MSGPACK"] = "false"

# Cell 14: LangSmith observability (optional — chatbot must work when this is off)
# Why default false: local Ollama stays local; cloud tracing sends run inputs/outputs off-machine.
# Why empty API key default: never hardcode secrets; leave blank until you copy a key into .env.
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false").strip().lower() in {"1", "true", "yes"}
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "").strip()
LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "ECommerceAI-Development").strip() or "ECommerceAI-Development"
LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT", "").strip()
LANGSMITH_WORKSPACE_ID = os.getenv("LANGSMITH_WORKSPACE_ID", "").strip()
