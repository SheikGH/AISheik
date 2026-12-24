# Experiments (Phase F)

Compare prompt versions, model answer styles, and LangGraph routing strategies **without rewriting** production LangChain / LangGraph / MCP / RAG code.

## Layout

```text
evals/experiments/
  configs/     # experiment definitions (what to compare)
  variants/    # offline prediction fixtures per variant
  results/     # generated reports (gitignored)
  README.md
```

Related datasets live in `evals/datasets/` (`chat_dev`, `rag_dev`, `router_dev`, …).

## Concepts

| Term | Meaning |
|------|---------|
| Experiment | One comparison with 2+ variants on the same dataset |
| Variant | One prompt / model / routing setting being scored |
| Fixture mode | Uses checked-in predictions so CI needs no Ollama |
| Winner | Highest heuristic average for a metric (not automatic production deploy) |

Important:

- Heuristic winners are **not** automatic production changes.
- Do not treat LLM-as-a-judge as ground truth.
- Human review still applies for flagged dataset rows.

## Available experiments

| Config | Compares | Dataset |
|--------|----------|---------|
| `prompt_general_v1_vs_v2` | Strict vs brief prompt answer fixtures | `chat_dev` |
| `model_answer_styles` | llama3.2-style vs concise RAG answers | `rag_dev` |
| `routing_rules_vs_hybrid` | Rules-only vs hybrid labelled routes | `router_dev` |

## How to run

From `ai-service/`:

```bash
# list experiments
python -m evals.run_experiment --list

# run one comparison
python -m evals.run_experiment --name routing_rules_vs_hybrid
python -m evals.run_experiment --name prompt_general_v1_vs_v2
python -m evals.run_experiment --name model_answer_styles

# run all
python -m evals.run_experiment --all
```

Reports:

- `evals/experiments/results/<name>.json`
- `evals/experiments/results/<name>.md`

## How to add a new experiment

1. Create or reuse a dataset in `evals/datasets/*.jsonl`.
2. Add variant fixtures under `evals/experiments/variants/`.
3. Add a config JSON under `evals/experiments/configs/` with:
   - `name`, `description`, `dataset`, `metric_keys`
   - `variants` (each with `id`, `label`, and either `fixture_file` or `prediction_mode: rules_only`)
4. Run `python -m evals.run_experiment --name your_config`.

## Routing experiment notes

- `rules_only` calls `classify_question()` locally (no Ollama).
- Ambiguous router_dev questions often fall through to `general` under rules-only, which is expected and useful for measuring hybrid value.
- `hybrid_fixture` uses labelled routes that match the dataset expectations.

## Prompt / model experiment notes

These fixture experiments simulate different prompt/model behaviours for learning and regression.

To try a real production change later:

1. Change the prompt/model in code or `.env`.
2. Capture new predictions.
3. Re-run the same experiment config.
4. Review human-critical cases before adopting a winner.
