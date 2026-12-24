# E-Commerce AI Service

Separate Python **FastAPI** service for a local LLM chatbot with **Ollama**.

**Public entry point is ASP.NET Core** (`:5006`). This service should bind to localhost (`127.0.0.1:8001`) and accept **internal AI JWTs** only (`INTERNAL_AI_JWT_*`, claim `token_use=ai_internal`). Angular must not call this port directly.

Security architecture: [`../docs/ai-security-architecture.md`](../docs/ai-security-architecture.md).  
Phase 7 index: [`../docs/phase7-documentation.md`](../docs/phase7-documentation.md).  
**Quality / reliability / performance Phase 8 (Units 0–5):** [`docs/phase8-quality-reliability-verification.md`](docs/phase8-quality-reliability-verification.md) (not the legacy learning `docs/phase-08-documentation.md`).

**Phase 9 (agentic):** Units 2–6 complete — structured `AgentPlan`, plan-constrained tools, ready-queue orchestration, HITL interrupt/resume (simulated), plus scenario matrix + `evals` agent suite. Execution/HITL flags default **false**. Fixture scores are **not** a production-readiness claim. See [`docs/phase9-agentic-ai-workflow-automation.md`](docs/phase9-agentic-ai-workflow-automation.md).

**Phase 10 Unit 6 (governance):** Units 6A–6D — inventory, prompt/model ids, `event=chat_execution` audit, and retention/config rollback playbook (no auto-purge job). See [`docs/phase10-unit6-ai-governance.md`](docs/phase10-unit6-ai-governance.md).

**Phase 10 Unit 7 (verification):** Units 7A–7D complete — scenario matrix, BFF AI-down/timeout tests, operator runbook, and in-process concurrency as the load substitute (no k6/Locust). Not a production-readiness claim. See [`docs/phase10-unit7-production-verification.md`](docs/phase10-unit7-production-verification.md).

**Phase 10 Unit 8 (acceptance):** 8A–8D complete — doc map, deploy diagram, ops pointers, readiness assessment, open-risk table, inventory pytest. Learning-host fit only; **not** production-certified. See [`docs/phase10-acceptance-report.md`](docs/phase10-acceptance-report.md).

### Security modules (Phases 2–6)

| Module | Role |
|--------|------|
| `app/security/prompt_channels.py` | Untrusted history / FAQ / tool framing |
| `app/security/redaction.py` | Secret-like scrubbing (prompts, logs, feedback) |
| `app/security/output_guardrails.py` | Post-generation scrub + prompt-leak refusal |
| `app/security/tool_audit.py` | Tool outcome audit without raw credentials |
| `app/security/chat_audit.py` | Chat/approval turn audit (ids, route, outcome — no message body) |
| `app/governance/prompt_versions.py` | Runtime prompt/model version ids for metrics and traces |
| `app/observability/trace_redaction.py` | LangSmith I/O privacy redaction |
| `app/services/mcp_client.py` / `order_tools.py` | Catalog allowlist + JWT-bound orders |
| `evals/` `--suite security` | Fixture adversarial security evaluation |

The chat endpoint uses **LangGraph** (`StateGraph` in `app/graph/workflow.py`) to coordinate **LangChain** (`ChatOllama` + prompt template + output parser), **RAG** (ChromaDB + `nomic-embed-text`), and **MCP** live catalog tools.
Health and model listing still use Ollama’s **native HTTP API**.

Learning path: [`docs/learning/LEARNING_PATH.md`](docs/learning/LEARNING_PATH.md). Manual testing: [`docs/learning/manual-testing.md`](docs/learning/manual-testing.md). Guides: [`langchain-basics`](docs/learning/langchain-basics.md), [`rag-basics`](docs/learning/rag-basics.md), [`advanced-rag`](docs/learning/advanced-rag.md), [`mcp-basics`](docs/learning/mcp-basics.md), [`langgraph-basics`](docs/learning/langgraph-basics.md), [`langgraph-hitl`](docs/learning/langgraph-hitl.md), [`langsmith-basics`](docs/learning/langsmith-basics.md), [`langsmith-monitoring`](docs/learning/langsmith-monitoring.md).

FAQ files in `ai-resources/faq/` are loaded, split, embedded with `nomic-embed-text`, and stored in ChromaDB (`data/chroma/`) for grounded RAG answers (`/api/knowledge/*` and `POST /api/ai/chat`).

**Advanced RAG** (default): query rewrite → hybrid vector+BM25 → rerank → cited grounded answer. Chat responses include `sources` / `found` for FAQ-backed turns. See [`docs/learning/advanced-rag.md`](docs/learning/advanced-rag.md).

**Observability (Phase 8 Unit 3):** chat may include additive `metrics` (route, `stages_ms`, actual token counts when Ollama exposes usage, `tokens_complete`). Angular may ignore the field. Restart the AI process after upgrading so live responses include `metrics`.

Live store catalog questions (products, prices, availability, categories) connect through **MCP** (`langchain-mcp-adapters` -> standalone `mcp-server/` over `stdio` -> ASP.NET Core `http://localhost:5006`). MCP catalog tools are **allowlisted** (`search_products`, `get_product_details`, `get_categories`).

**Customer orders** are **not** in `mcp-server/` (that process is anonymous). They use ai-service-bound tools `get_my_orders` / `get_my_order_by_id` (`app/services/order_tools.py`) that call ASP.NET `GET /api/ai-internal/orders*` with the inbound internal AI JWT (User role only; never trust `customer_id` tool args). See [`../docs/order-ownership-tools-design.md`](../docs/order-ownership-tools-design.md) and the exception note in [`../mcp-server/README.md`](../mcp-server/README.md).

Optional **LangSmith** observability/evaluation is configured via `LANGSMITH_*` env vars (`app/observability/`). Tracing is off by default; the chatbot works when LangSmith is disabled or unreachable. Datasets/experiments live under `evals/`. Feedback run ownership is authorized by ASP.NET (`AiRunOwnerships`); this service requires an internal JWT and uploads to LangSmith.

**Multi-instance Postgres:** opt-in via `LANGGRAPH_CHECKPOINT_BACKEND=postgres` + `LANGGRAPH_CHECKPOINT_POSTGRES_URI` (Step A factory). Default local learning remains SQLite; see `docs/multi-instance-checkpointer-design.md`.

**Admin FAQ UI:** Angular `/admin/knowledge` calls ASP.NET `/api/knowledge/*` with an **Admin** user JWT. ASP.NET forwards an internal AI JWT with the Admin role. There is no `X-Admin-Key` path.

**LangSmith thumbs:** when tracing is on, chat returns `langsmith_run_id` and the Angular widget shows helpful / not-helpful buttons (`POST /api/ai/feedback` via ASP.NET).

### Load the FAQ into ChromaDB (RAG)

```powershell
ollama pull nomic-embed-text
python -m scripts.ingest_faq                       # add new and changed FAQ files
python -m scripts.ingest_faq --reindex --confirm   # delete everything, then rebuild
```

Run these from `ai-service/`. Nothing is ingested at startup. The `--reindex` command is the only one that deletes stored chunks wholesale.

If a Phase B database (built before retrieval) is found, ingestion and retrieval stop with a message asking for `--reindex --confirm` once. The new index uses cosine similarity; the old one used Euclidean distance.

### Try retrieval (RAG Phase C + Advanced)

```powershell
python -m scripts.try_retrieval "How can I reset my password?"         # matches that pass RETRIEVAL_MIN_SCORE
python -m scripts.try_retrieval --all-scores "Write me a poem"         # every score, to tune the threshold
python -m scripts.try_retrieval "Forgot Password link not working — where is it?"
```

### Ask the FAQ (RAG Phase D)

```powershell
python -m scripts.try_rag "How long does standard shipping take?"     # answer from llama3.2:3b, plus sources
python -m scripts.try_rag "Do you sell shoes?"                        # fixed "not found" reply, model not called
```

### Evaluate Advanced RAG (Step 5–6)

```powershell
python -m evals.compare_rag                 # baseline vs advanced (fixtures)
python -m evals.compare_rag --live          # optional live Ollama/Chroma measurement
python -m pytest tests/test_advanced_rag_examples.py tests/test_compare_rag.py -q
```

Full Advanced RAG guide: [`docs/learning/advanced-rag.md`](docs/learning/advanced-rag.md).

### Knowledge base API (RAG Phase E)

These routes sit beside the chat routes. `POST /api/ai/chat` also returns FAQ `sources` and `found` when the LangGraph turn used RAG.

| Method and path | Who (via ASP.NET BFF) | What |
|-----------------|----------------------|------|
| `GET /api/knowledge/status` | Admin internal JWT | ChromaDB state, counts, embedding model |
| `GET /api/knowledge/documents` | Admin internal JWT | Stored FAQ files with chunk counts |
| `POST /api/knowledge/ask` | User/Admin internal JWT | Answer from the FAQ: `answer`, `found`, `sources` (with excerpts) |
| `POST /api/knowledge/ingest` | Admin internal JWT | Load and update the FAQ folder |
| `DELETE /api/knowledge/documents?source_path=faq/x.md` | Admin internal JWT | Remove one file's chunks from ChromaDB (the file on disk stays) |

Browser callers hit ASP.NET first. Python validates the internal JWT (`app/auth/internal_jwt.py`) and requires Admin for status/documents/ingest/delete. Reindex stays a command-line step (`--reindex --confirm`) and is not an HTTP route.

Coding style: short, notebook-like modules — see [`docs/simple-style-notes.md`](docs/simple-style-notes.md).  
Phase notes: [`docs/`](docs/).

---

## What you need

| Item | Notes |
|------|--------|
| Python 3.11+ | Tested with Python 3.13 |
| Ollama | https://ollama.com/ |
| Model | `llama3.2:3b` (or change in `.env`) |

---

## 1. Python environment setup

```powershell
cd ai-service
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
cd ai-service
python3 -m venv .venv
source .venv/bin/activate
```

---

## 2. Install dependencies

```powershell
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` if needed. **Never commit `.env`** (it is in `.gitignore`).

---

## 3. Ollama configuration

1. Start Ollama (app or background service).
2. Pull the model:

```powershell
ollama pull llama3.2:3b
```

3. Confirm:

```powershell
ollama list
```

### Resource limits (Phase 10 Unit 5A)

Rate limits, deadlines, concurrency, and size caps are **different controls**. Full beginner map: [`docs/phase10-unit5-cost-resource-limits.md`](docs/phase10-unit5-cost-resource-limits.md).

| Kind | Default example | Where |
|------|-----------------|-------|
| Rate limit | Chat 10 / 60s per user | ASP.NET `AiRateLimiting` |
| Deadline | Chat turn 90s (BFF 120s) | `CHAT_DEADLINE_SECONDS` / `AiService:TimeoutSeconds` |
| Concurrency | Ollama chat 2 + MCP 2 in-flight | `OLLAMA_MAX_INFLIGHT` / `MCP_MAX_INFLIGHT` |
| Size / RAG | Message 8000 chars; top_k 4 | Pydantic + `RETRIEVAL_TOP_K` |

Unit 5A documents the map. Unit 5B adds answer `num_predict` (default 1024). Unit 5C adds the Ollama chat concurrency gate (default 2). Unit 5D tightens Staging chat rate to 6/60s and documents opt-in dependency cooldown (still default off; no daily quota).

### Environment variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama HTTP base URL |
| `OLLAMA_MODEL` | `llama3.2:3b` | Chat model name |
| `OLLAMA_TIMEOUT_SECONDS` | `60` | Per-call Ollama timeout (not the total chat deadline) |
| `OLLAMA_NUM_PREDICT` | `1024` | Max new tokens for chat / RAG / MCP answers (`0` = no override) |
| `OLLAMA_NUM_CTX` | empty / `0` | Optional context window override; unset keeps Ollama default |
| `OLLAMA_MAX_INFLIGHT` | `2` | Max concurrent chat turns holding an Ollama slot in this process |
| `CHAT_DEADLINE_SECONDS` | `90` | Total Python chat turn deadline (keep under BFF 120s) |
| `CHAT_CLEANUP_RESERVE_SECONDS` | `5` | Time reserved for cancel/timeout checkpoint rollback |
| `MCP_MAX_INFLIGHT` | `2` | Max concurrent MCP stdio sessions in this process |
<!-- In AI and Python LLM development, temperature is a hyperparameter that controls the randomness and creativity of a model's output by adjusting the probability distribution of the next predicted word (token). It is not a built-in Python feature, but a setting passed to AI libraries (like Ollama, OpenAI, or PyTorch). -->
| `OLLAMA_TEMPERATURE` | `0.7` | Sampling temperature |
| `MAX_CONVERSATION_HISTORY` | `40` | Max past messages sent to the model per chat (newest kept) |
| `KNOWLEDGE_DIR` | `ai-resources` | Knowledge root. A relative path starts at the repo root. Only `faq/` is read so far. |
| `CHUNK_SIZE` | `500` | Maximum characters in one FAQ chunk |
| `CHUNK_OVERLAP` | `100` | Characters repeated at the start of the next chunk |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Model that turns text into vectors (never the chat model) |
| `CHROMA_DIR` | `data/chroma` | ChromaDB folder. A relative path starts at `ai-service/` |
| `CHROMA_COLLECTION_NAME` | `ecommerce_faq` | Name of the ChromaDB collection |
| `RETRIEVAL_TOP_K` | `4` | Most FAQ matches kept for one question |
| `RETRIEVAL_MIN_SCORE` | `0.55` | Minimum cosine similarity (0 to 1). Below it, the FAQ has no relevant answer |
| `QUERY_REWRITE_ENABLED` | `true` | Rewrite chatty questions into short FAQ search queries (falls back to original) |
| `HYBRID_RETRIEVAL_ENABLED` | `true` | Fuse vector similarity with BM25 keyword ranking |
| `RETRIEVAL_CANDIDATE_POOL` | `20` | Vector candidates fetched before fusion |
| `BM25_CANDIDATE_POOL` | `20` | BM25 candidates kept before fusion |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant |
| `BM25_RESCUE_MIN_SCORE` | `2.0` | Minimum BM25 score required for keyword rescue |
| `BM25_RESCUE_VECTOR_NEAR_MISS` | `0.05` | How far below `RETRIEVAL_MIN_SCORE` BM25 may rescue |
| `RETRIEVAL_METADATA_FILTER` | empty | Optional default JSON metadata filter for retrieval |
| `RERANK_ENABLED` | `true` | Reorder retrieved chunks against the original question before answering |
| `RERANK_MODE` | `simple` | `simple` (local score blend) or `llm` (Ollama order; falls back to simple) |
| `RERANK_MODEL` | empty | Optional Ollama model for `llm` mode; empty reuses `OLLAMA_MODEL` |
| `RERANK_CANDIDATES` | `10` | Candidates scored by rerank before cutting to `RETRIEVAL_TOP_K` |
| `RAG_TEMPERATURE` | `0.2` | Creativity of FAQ answers (Phase D). Low, so answers stay close to the FAQ wording |
| `INTERNAL_AI_JWT_ISSUER` | `ECommerceAI.Backend` | Must match backend `InternalAiJwt:Issuer` |
| `INTERNAL_AI_JWT_AUDIENCE` | `ECommerceAI.AiService` | Must match backend `InternalAiJwt:Audience` |
| `INTERNAL_AI_JWT_KEY` | (required) | Dedicated HMAC key (min 32 chars); must match backend; never reuse browser JWT key |
| `INTERNAL_AI_JWT_ALGORITHM` | `HS256` | Signing algorithm |
| `BACKEND_API_BASE_URL` | `http://localhost:5006` | ASP.NET base URL for ai-service-bound order tools (`/api/ai-internal/orders`) |
| `BACKEND_API_TIMEOUT_SECONDS` | `15` | Timeout for order-tool HTTP calls |
| `MCP_ENABLED` | `true` | Turn live MCP catalog tool integration on or off |
| `MCP_SERVER_DIR` | `mcp-server` | Path to the standalone MCP server folder (relative to repo root) |
| `MCP_SERVER_PYTHON` | empty | Optional Python executable override for `mcp-server` (auto-detects `mcp-server/.venv`) |
| `MCP_TIMEOUT_SECONDS` | `20` | Timeout in seconds for MCP startup, discovery, and tool execution |
| `MCP_MAX_TOOL_ROUNDS` | `2` | Maximum tool-calling rounds per chat turn |
| `MCP_TEMPERATURE` | `0.1` | Low sampling temperature for accurate tool selection and factual catalog answers |
| `LANGGRAPH_LLM_ROUTING` | `true` | Enable structured-output LLM routing fallback for ambiguous questions |
| `LANGGRAPH_ROUTER_TEMPERATURE` | `0.0` | Deterministic temperature for structured routing decisions |
| `LANGGRAPH_ROUTER_MODEL` | `qwen2.5:7b` | Ollama model used only for routing (chat answers still use `OLLAMA_MODEL`) |
| `AGENT_PLANNING_ENABLED` | `true` | Phase 9 Unit 2: route multi-step business goals to structured planning |
| `AGENT_PLAN_MAX_TASKS` | `8` | Hard cap on tasks in one `AgentPlan` |
| `AGENT_PLANNER_MODEL` | router model | Ollama model for structured planning (empty = router model) |
| `AGENT_TOOL_EXECUTION_ENABLED` | `false` | Phase 9 Unit 3: execute allowlisted tools from a valid plan |
| `AGENT_MAX_TOOL_CALLS` | `6` | Max tool invokes per agent turn when execution is enabled |
| `AGENT_MAX_WORKFLOW_STEPS` | `12` | Phase 9 Unit 4: max ready-queue steps per agent turn |
| `AGENT_HITL_ENABLED` | `false` | Phase 9 Unit 5: pause consequential actions for human approve/reject |
| `AGENT_APPROVAL_EXPIRY_MINUTES` | `30` | Pending HITL approval TTL |
| `AGENT_LIVE_WRITES_ENABLED` | `false` | After HITL approve: live ASP.NET cancel/place for `cancel_order` / `place_order` (else simulated) |
| `AI_SERVICE_HOST` | `127.0.0.1` | Bind host (prefer localhost; do not publish publicly) |
| `AI_SERVICE_PORT` | `8001` | Bind port |
| `LOG_LEVEL` | `INFO` | Logging level |

---

## 4. Start the service

```powershell
cd ai-service
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```

Prefer `127.0.0.1` so the browser cannot reach this service. Use ASP.NET (`http://localhost:5006/api/ai/...`) as the public API.

| Link | URL |
|------|-----|
| Swagger UI (local debug) | http://127.0.0.1:8001/docs |
| ReDoc | http://127.0.0.1:8001/redoc |
| Meta | http://127.0.0.1:8001/ |

---

## 5. API endpoints

Protected routes require `Authorization: Bearer <internal AI JWT>` (`token_use=ai_internal`). Prefer calling through ASP.NET (`http://localhost:5006/api/...`) after signing in. Direct `curl` to `:8001` is for local debugging with a minted internal token only.

### `GET /api/ai/health`

Checks **real** Ollama connectivity. Does **not** report success if Ollama is down.

```powershell
curl http://127.0.0.1:8001/api/ai/health -H "Authorization: Bearer <internal-ai-jwt>"
# Prefer: curl http://localhost:5006/api/ai/health
```

Healthy example:

```json
{
  "status": "ok",
  "ollama_status": "connected",
  "model": "llama3.2:3b"
}
```

Degraded example (Ollama down):

```json
{
  "status": "degraded",
  "ollama_status": "unavailable",
  "model": "llama3.2:3b"
}
```

### `GET /api/ai/models`

Lists models from the local Ollama install.

```powershell
curl http://localhost:8001/api/ai/models
```

Example:

```json
{
  "models": [
    { "name": "llama3.2:3b", "size": 2019393189, "modified_at": "..." }
  ],
  "configured_model": "llama3.2:3b"
}
```

### `POST /api/ai/chat`

Sends a user message (optional history) through the LangGraph workflow (`general`, `rag`, `mcp`, or `mixed`).

**Checkpointing:** conversations are keyed by a server-owned `thread_id = {verifiedUserId}:{conversationId}` (never client-supplied). Backend is selected with `LANGGRAPH_CHECKPOINT_BACKEND`:

| Backend | Saver | Survives restart | Typical use |
|---------|--------|------------------|-------------|
| `sqlite` (default) | `AsyncSqliteSaver` | Yes (file under `LANGGRAPH_CHECKPOINT_SQLITE_PATH`, default `data/checkpoints/langgraph.sqlite`) | Local single-instance learning |
| `memory` | `InMemorySaver` | No | Pytest / explicit rollback |
| `postgres` (opt-in) | `AsyncPostgresSaver` + pool | Yes (`LANGGRAPH_CHECKPOINT_POSTGRES_URI`) | Multi-instance / multi-worker (Step A+) |

FastAPI lifespan opens the saver once and closes SQLite/Postgres on shutdown. On Turn 2+, the server validates checkpoint `user_id` **and** `conversation_id` against the JWT principal / request **before** `ainvoke`, resumes from the checkpoint, and ignores duplicate client `conversation_history`. Failed turns roll back via `RemoveMessage`. Default remains SQLite; Postgres is opt-in (see `docs/multi-instance-checkpointer-design.md`).

**Chat request security (`POST /api/ai/chat`):**

| Condition | HTTP |
|-----------|------|
| Supported body only (`message`, optional `conversation_id`, optional `conversation_history`) | 200 |
| Extra/spoof fields (`thread_id`, `user_id`, …) — Pydantic `extra=forbid` | 422 |
| Malformed `conversation_id` (`:`, `/`, `\`, spaces, >128 chars) | 400 |
| Checkpoint ownership mismatch or unverifiable (`user_id` / `conversation_id`) | 403 |
| Missing/invalid internal JWT | 401 |

Angular sends only the supported fields; clients cannot supply checkpoint keys.

When `AGENT_HITL_ENABLED=true` and a turn pauses for approval, chat may return `awaiting_approval=true` plus `approval_id` / summary fields. Resume with:

### `POST /api/ai/approvals/decision`

```json
{
  "conversation_id": "demo-001",
  "approval_id": "<from chat response>",
  "approved": true,
  "reviewer_note": "Verified with customer"
}
```

Approving runs a **simulated** action by default. With `AGENT_LIVE_WRITES_ENABLED=true`, approved `cancel_order` calls ASP.NET `POST /api/ai-internal/orders/{id}/cancel`, and approved `place_order` calls `POST /api/ai-internal/orders` (current cart only). BFF path: `POST /api/ai/approvals/decision` on ASP.NET.

**Phase 4 validation:** `tests/test_phase4_unit4_validation.py` exercises FastAPI lifespan restart recovery, cross-user isolation after restart, and four-route LangGraph behavior against a **temporary** SQLite file (never the local `data/checkpoints/langgraph.sqlite` learning DB).

#### Example request

```json
{
  "message": "What is a shopping cart?",
  "conversation_id": "demo-001",
  "conversation_history": [
    { "role": "user", "content": "Hello" },
    { "role": "assistant", "content": "Hi! How can I help with your store?" }
  ]
}
```

PowerShell:

```powershell
curl -X POST http://localhost:8001/api/ai/chat `
  -H "Content-Type: application/json" `
  -d "{\"message\":\"What is a shopping cart?\",\"conversation_id\":\"demo-001\"}"
```

#### Example response

```json
{
  "conversation_id": "demo-001",
  "user_message": "What is a shopping cart?",
  "assistant_message": "A shopping cart holds items a customer intends to buy before checkout.",
  "model": "llama3.2:3b",
  "response_time": 1.234,
  "sources": [],
  "found": null,
  "langsmith_run_id": null,
  "metrics": {
    "correlation_id": "...",
    "route": "general",
    "stages_ms": { "route": 1.2, "general_generate": 900.0 },
    "tokens": { "prompt": 120, "completion": 40, "total": 160, "source": "ollama" },
    "model_calls": 1,
    "tokens_complete": true,
    "errors": []
  }
}
```

| Field | Meaning |
|-------|---------|
| `conversation_id` | Client id, or a new UUID if omitted |
| `user_message` | Echo of the message you sent |
| `assistant_message` | Reply from Ollama |
| `model` | Configured model name |
| `response_time` | Seconds for the graph turn (unchanged semantics) |
| `sources` / `found` | FAQ evidence when RAG/mixed used |
| `langsmith_run_id` | Present when LangSmith tracing is on |
| `metrics` | Optional operational timings/tokens (Unit 3); null tokens when usage metadata missing |

---

## 6. Run tests

Tests **mock** Ollama — no running LLM required.

```powershell
cd ai-service
.\.venv\Scripts\Activate.ps1
# Offline suite (no live Ollama required):
python -m pytest -q --ignore=tests/test_mcp_integration.py --ignore=tests/test_order_tools_live.py -k "not live_"
```

Phase 8 verification hub (counts, baselines, reliability): [`docs/phase8-quality-reliability-verification.md`](docs/phase8-quality-reliability-verification.md).  
Deferred-by-design pack (metrics UI, cooldown, latency sampler, multi-instance design): [`docs/phase8-deferred-by-design.md`](docs/phase8-deferred-by-design.md).

Covered:

- Health (connected / unavailable)
- Chat success + validation errors
- Ollama unavailable / model not found
- Models listing
- ChatService history / conversation id / history limit / LangChain message types
- LangChain prompt template order (system, history, question)
- LangChain pipeline with a fake model, and error mapping (404, connection refused, timeout, unexpected)
- OllamaService HTTP error handling

---

## 7. Project layout

```text
ai-service/
  app/
    main.py                  # FastAPI app + logging
    config.py                # .env / os.getenv settings
    api/
      routes.py              # /api/ai/* endpoints
      knowledge_routes.py    # /api/knowledge/* RAG endpoints
    graph/
      state.py               # ChatGraphState TypedDict + RouteDecision schema
      question_rules.py      # fast 4-way keyword rules + mixed-question splitting
      nodes.py               # 6 workflow nodes + conditional edge selectors
      mcp_subgraph.py        # bounded ToolNode subgraph (catalog MCP + order tools)
      checkpointer.py        # memory/sqlite saver factory + lifespan helpers
```text
      workflow.py            # StateGraph + ownership gate + cancel-safe rollback + thread lock
      thread_locks.py        # per owned-thread checkpoint serialization (Unit 4)
      hitl_demo.py           # standalone Human-in-the-Loop interrupt/resume demo
    auth/
      request_context.py     # per-request Authorization ContextVar (order tools; not checkpointed)
    observability/
      ai_metrics.py          # per-request stages_ms + actual token capture (Unit 3)
      deadline.py            # chat deadline ContextVar (Unit 4)
    services/
      langchain_service.py   # ChatOllama, prompt template, LCEL chain, error mapping
      ollama_service.py      # health + model list over HTTP (no LangChain)
      chat_service.py        # history conversion and one chat turn (calls run_chat_graph)
      retrieval_service.py   # ChromaDB semantic retrieval
      rag_chain.py           # grounded FAQ answering
      mcp_client.py          # stdio MCP client, allowlist, semaphore, argument validation
      order_tools.py         # get_my_orders / get_my_order_by_id (User-only; not in mcp-server)
      exceptions.py          # simple error types
    models/
      schemas.py             # request/response shapes (includes optional metrics)
  scripts/                   # ingest_faq, try_retrieval, try_rag, eval_llm_router
  tests/                     # pytest (mocked LLM + live-stack integration tests)
  evals/                     # Phase 8 datasets, evaluators, baselines
  docs/                      # phase notes + learning guides + Phase 8 verification hub
  requirements.txt
  .env.example
  README.md
```

Flow:

```text
Client JSON (via ASP.NET BFF)
  -> routes.py             (disconnect watch; 504 deadline / 499 disconnect)
  -> chat_service.py       (deadline + metrics ContextVars; conversation_id + history)
  -> app/graph/workflow.py (owned thread lock + ownership gate + StateGraph)
       -> understand_question -> route_question (rules + qwen2.5:7b structured fallback)
       -> general | rag | mcp (semaphore) | mixed
       -> combine_results -> generate_final_answer (+ MCP groundedness where applicable)
  -> response JSON (ChatResponse + optional metrics)
```

---

## 8. Troubleshooting

| Symptom | What to check |
|---------|----------------|
| Health shows `unavailable` | Is Ollama running? Try `http://localhost:11434` |
| Chat returns 404 model error | `ollama pull llama3.2:3b` or change `OLLAMA_MODEL` |
| Chat returns 503 | Ollama down, wrong `OLLAMA_BASE_URL`, or firewall |
| Chat returns **504** | Total chat deadline (`CHAT_DEADLINE_SECONDS`, default 90); keep under BFF 120s |
| Chat returns **499** | Client disconnected mid-request (ASGI disconnect cancel) |
| Catalog “busy / unavailable” soft reply | MCP down or `MCP_MAX_INFLIGHT` saturated |
| Chat “AI model is busy” **503** | `OLLAMA_MAX_INFLIGHT` saturated until deadline |
| Live response missing `metrics` | Restart AI service so Unit 3 code is loaded |
| Request timeout | Raise `OLLAMA_TIMEOUT_SECONDS` (cold start can be slow); also see deadline knobs |
| Port already in use | Change port or stop the other process on `8001` |
| Import / package errors | Activate `.venv`, then `pip install -r requirements.txt` |
| Empty assistant reply | Check Ollama logs; confirm model name with `ollama list` |

More detail: [`docs/phase8-quality-reliability-verification.md`](docs/phase8-quality-reliability-verification.md) § troubleshooting.

---

## Learning path

1. Native HTTP client (done - still used for health and model list).
2. LangChain wrappers (done - `ChatOllama`, prompt templates, `StrOutputParser`; see `docs/learning/langchain-basics.md`).
3. RAG with ChromaDB + `nomic-embed-text` (done - see `docs/learning/rag-basics.md`).
4. MCP read-only catalog tools (done - see `docs/learning/mcp-basics.md`).
5. LangGraph stateful workflow, `ToolNode`, checkpointing, and HITL demo (done - see `docs/learning/langgraph-basics.md`).
