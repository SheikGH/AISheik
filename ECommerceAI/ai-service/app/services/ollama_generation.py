"""
Ollama generation budgets (Phase 10 Unit 5B).

What this file does:
  1) Reads configurable num_predict / optional num_ctx from app config
  2) Returns kwargs for answer-producing ChatOllama constructors
  3) Never invents token usage numbers (metrics still use usage_metadata only)

Router / planner / rewrite / rerank keep their own short prompts and do not
use these answer budgets unless a later unit explicitly opts them in.
"""

from typing import Any

from app import config


def ollama_generation_kwargs() -> dict[str, Any]:
    """
    Safe ChatOllama options for customer-facing generation.

    - num_predict > 0 → pass through (caps completion length)
    - num_ctx > 0 → pass through (optional context window)
    - otherwise omit the key so Ollama keeps its model default
    """
    options: dict[str, Any] = {}
    num_predict = int(getattr(config, "OLLAMA_NUM_PREDICT", 0) or 0)
    if num_predict > 0:
        options["num_predict"] = num_predict
    num_ctx = int(getattr(config, "OLLAMA_NUM_CTX", 0) or 0)
    if num_ctx > 0:
        options["num_ctx"] = num_ctx
    return options
