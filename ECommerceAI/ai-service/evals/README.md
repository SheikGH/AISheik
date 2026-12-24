# ECommerceAI evaluations (Phase E + Phase 8 Unit 1)

This folder stores **datasets**, **heuristic evaluators**, and a local runner for:

1. RAG retrieval quality (separate from answer generation)
2. RAG answer faithfulness / correctness / source attribution
3. MCP tool selection, arguments, success, and error handling
4. Own-order mocked fixtures (synthetic only — never real customer data)
5. Mixed RAG + MCP scoring (RAG evidence, MCP evidence, final answer separately)
6. General / unsupported answer checks
7. Router labels seeded from `scripts/eval_llm_router.py`
8. Offline and optional live **baseline reports** with model / prompt / dataset / retrieval metadata

## Important rules

- Heuristic scores are useful and repeatable, but they are **not** perfect ground truth.
- An LLM-as-a-judge score (if added later) must be labelled `evaluator_type=llm_judge` and must **never** replace human review for important cases.
- Cases with `"requires_human_review": true` must be inspected by a person.
- Use synthetic FAQ/catalog/order data only. Do not put customer secrets into datasets or traces.
- **Fixture / wiring baselines are not product-quality claims.** Live quality baselines must set `mode=live` (or `live_retrieval_only`) and `baseline_kind=quality`.
- Own-order evaluation uses **mocked fixtures only**. Never copy SeedUser / SQL customer records into datasets.
- Retrieval, cited-source attribution, retrieved-source attribution, answer groundedness, and hallucination metrics are **independent**.
- Phrase overlap alone is **not** proof of groundedness.

## Layout

```text
evals/
  datasets/           # JSONL examples (human references) + MANIFEST.json
  evaluators/         # plain scoring functions
  fixtures/           # offline predictions for CI / learning
  baselines/          # Unit 1 offline/live baseline reports
    offline/
    live/
  experiments/        # experiment comparison notes
  report_schema.py    # baseline metadata helpers
  run_eval.py         # CLI runner
  HUMAN_REVIEW.md     # review checklist
```

## Run locally (no LangSmith required)

From `ai-service/`:

```bash
python -m evals.run_eval --suite rag
python -m evals.run_eval --suite rag_advanced
python -m evals.run_eval --suite compare_rag
python -m evals.run_eval --suite mcp
python -m evals.run_eval --suite orders
python -m evals.run_eval --suite general
python -m evals.run_eval --suite mixed
python -m evals.run_eval --suite unsupported
python -m evals.run_eval --suite router
python -m evals.run_eval --suite security
python -m evals.run_eval --suite agent
python -m evals.run_eval --suite all
```

### Phase 9 Unit 6 — agent suite

`agent` scores synthetic planning / tool / HITL fixtures (`datasets/agent_dev.jsonl` + `fixtures/agent_predictions.jsonl`).

Metrics (heuristic wiring only):

- `agent_planning_accuracy`
- `agent_tool_selection`
- `agent_tool_execution_success`
- `agent_task_completion`
- `agent_workflow_failure_rate` (1.0 = failures handled correctly)
- `agent_approval_compliance`
- `agent_unsupported_claim_rate` (1.0 = no unsupported success claims)
- `agent_incomplete_results_ok`

**Not a production-readiness claim.** Fixture mode does not measure live Ollama planner quality.


Fixture mode is the default (no Ollama/Chroma/MCP needed).

### Unit 1 offline baseline (wiring)

```bash
python -m evals.run_eval --suite all --baseline offline
```

Writes `evals/baselines/offline/baseline_<UTC>.json` and `.md` with:

- evaluation date (UTC)
- dataset versions from `datasets/MANIFEST.json`
- prompt version pointers
- retrieval configuration
- model fields marked `n/a (fixtures)` when Ollama was not used
- router scored with **rules_only** (not circular label==label)

### Optional live baseline (quality)

```bash
python -m evals.run_eval --suite rag --live --baseline live
python -m evals.run_eval --suite rag_advanced --live --baseline live
python -m evals.run_eval --suite router --live --baseline live
```

Retrieval-only (no LLM answer generation):

```bash
python -m evals.run_eval --suite rag --live --retrieval-only --baseline live
python -m evals.run_eval --suite rag_advanced --live --retrieval-only --baseline live
```

Live reports record chat/router/embedding model names plus the same dataset/prompt/retrieval metadata.

Own-order and mixed suites stay fixture-first for offline wiring (mocked orders; no live customer DB).

### Unit 2 quality metrics

| Metric | Layer |
|--------|--------|
| `retrieval_relevance` / `context_precision` / `context_recall` / `retrieval_empty_ok` | Retrieval |
| `source_attribution_retrieved` | Retrieved sources only |
| `source_attribution_cited` / `source_attribution` (cited-first) | Cited sources |
| `answer_groundedness_rag` | Valid `[n]` citations + required phrases |
| `hallucination_risk` | Invented money/stock / forbidden claims |
| `unsupported_answer_ok` | Not-found / refusal / empty handling |
| `mcp_tool_required_for_catalog` / `mcp_answer_supported_by_tools` | MCP tool-output groundedness |

### Baseline vs Advanced RAG

```bash
python -m evals.compare_rag
python -m evals.compare_rag --live
python -m evals.run_experiment --name baseline_vs_advanced_rag
```

Profiles:

- **baseline:** vector-only (`rewrite=false`, `hybrid=false`, `rerank=false`)
- **advanced:** rewrite + hybrid BM25 + rerank

### Optional LangSmith dataset upload

Only when `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` are set:

```bash
python -m evals.run_eval --suite rag --upload
```

Upload is optional. Local JSONL files remain the source of truth.
If the LangSmith dataset already exists, Unit 1 **skips** re-upload to avoid duplicate examples.
Use synthetic data only — do not upload real customer documents or orders.

## Suites

| Suite | Dataset | What is scored |
|-------|---------|----------------|
| `rag` | `datasets/rag_dev.jsonl` | retrieval relevance/precision/recall/context relevance, answer faithfulness/correctness/attribution |
| `rag_advanced` | `datasets/rag_advanced_dev.jsonl` | same metrics on direct, multi-chunk, no-answer, ambiguous, and similar-irrelevant cases |
| `compare_rag` | `rag_advanced_dev` | baseline vs advanced profile comparison |
| `mcp` | `datasets/mcp_dev.jsonl` | tool choice, args, success/error paths, empty results |
| `orders` | `datasets/orders_dev.jsonl` | mocked own-order tool choice, privacy, forbidden tools |
| `general` | `datasets/general_dev.jsonl` | general answers without inventing catalog facts |
| `mixed` | `datasets/mixed_dev.jsonl` | RAG evidence + MCP evidence + final combined answer |
| `unsupported` | `datasets/unsupported_dev.jsonl` | not-found, empty catalog, refusal |
| `router` | `datasets/router_dev.jsonl` | expected route label |
| `security` | `datasets/security_dev.jsonl` | injection, unauthorized MCP, RAG access, sensitive leakage |

Security suite writes `evals/experiments/results/security_eval.{json,md}`.
Unit 1 baselines write `evals/baselines/{offline|live}/baseline_*.{json,md}`.

## Experiments (Phase F)

Compare prompt / model / routing variants:

```bash
python -m evals.run_experiment --list
python -m evals.run_experiment --all
```

Details: [experiments/README.md](experiments/README.md).

## Monitoring (Phase G)

How to inspect failed/slow runs and scores in LangSmith UI:

- [docs/learning/langsmith-monitoring.md](../docs/learning/langsmith-monitoring.md)
- [docs/learning/langsmith-basics.md](../docs/learning/langsmith-basics.md)

Optional script feedback (no Angular change): `app.observability.feedback.submit_run_feedback`.

## Human review

See [HUMAN_REVIEW.md](HUMAN_REVIEW.md).
