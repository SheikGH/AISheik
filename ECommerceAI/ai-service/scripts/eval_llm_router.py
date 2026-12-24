"""
Test the LLM router against the live Ollama model (llama3.2:3b).

Run from ai-service/:
  python -m scripts.eval_llm_router
  python -m scripts.eval_llm_router --repeats 3
  $env:LANGGRAPH_ROUTER_MODEL="qwen2.5:7b"; python -m scripts.eval_llm_router   (test another router model)

What it does:
  1) Checks that Ollama is running and the chat model in OLLAMA_MODEL is installed
  2) Sends each labelled question to the real structured-output router (classify_question_with_llm)
  3) Records the route, reason, sub-queries, timing, and whether it fell back to "general"
  4) Prints a summary and writes docs/router-eval-results.md

Why the Ollama check comes first:
  If Ollama is down, every call falls back to "general". That would look like a 100% fallback
  rate, so the script stops with a clear message instead of recording fake results.

Why only some questions are sent to the LLM:
  In production, keyword rules route clear questions. The LLM only sees questions the rules miss.
  The labelled CASES below are written to miss the rules, so they really test the LLM router.
"""

# Cell 1: imports
import argparse
import asyncio
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

from app import config
from app.graph.nodes import classify_question_with_llm, is_simple_greeting_or_short
from app.graph.question_rules import classify_question

FALLBACK_MARKER = "defaulted to 'general'"


# Cell 1b: one report file per router model, so runs with different models do not overwrite each other
# Example: "qwen2.5:7b" -> docs/router-eval-qwen2.5-7b.md
def report_path_for(model_name: str) -> Path:
    slug = model_name.replace(":", "-").replace("/", "-")
    return Path(__file__).resolve().parents[1] / "docs" / f"router-eval-{slug}.md"


# Cell 2: labelled questions (expected route is a human judgment used to score the model)
# Why these phrasings: they avoid the keyword rules, so production would send them to the LLM.
CASES = [
    # rag: store policy / FAQ wording without the usual keywords
    {"question": "If my package arrives broken, what happens next?", "expected": "rag"},
    {"question": "How long until my parcel reaches my front door?", "expected": "rag"},
    {"question": "Can I get my money back after I cancel?", "expected": "rag"},
    {"question": "I forgot my login details, what should I do?", "expected": "rag"},
    {"question": "Do you accept cards from customers abroad?", "expected": "rag"},
    {"question": "How do I change the email address on my account?", "expected": "rag"},
    {"question": "Is there a guarantee on the things you sell?", "expected": "rag"},
    {"question": "What happens if I am not happy with what I bought?", "expected": "rag"},
    {"question": "How soon after paying will my order leave your warehouse?", "expected": "rag"},
    {"question": "Can I swap an item for a different size?", "expected": "rag"},
    {"question": "My order from last week has not arrived yet, what should I do?", "expected": "rag"},
    # mcp: live catalog wording without the usual keywords
    {"question": "What gadgets do you have under 500 dollars?", "expected": "mcp"},
    {"question": "Do you carry anything for gaming?", "expected": "mcp"},
    {"question": "Show me your cheapest items.", "expected": "mcp"},
    {"question": "Which music players are in your range?", "expected": "mcp"},
    {"question": "I'm looking for a gift for my dad, what is on offer?", "expected": "mcp"},
    {"question": "Tell me about the sound equipment you sell.", "expected": "mcp"},
    {"question": "What is the most popular thing you sell right now?", "expected": "mcp"},
    {"question": "Do you have any items that run on batteries?", "expected": "mcp"},
    {"question": "Can you list the departments in your store?", "expected": "mcp"},
    {"question": "Which brands of running gear do you sell?", "expected": "mcp"},
    # mixed: catalog part and policy part in one message
    {"question": "I want something for music, and what happens when something arrives broken?", "expected": "mixed"},
    {"question": "Recommend something for the gym, and tell me how you handle faulty items.", "expected": "mixed"},
    {"question": "Any good options for a home office? Also what if the item I receive is defective?", "expected": "mixed"},
    {"question": "Suggest a travel gadget and explain what happens if it breaks on the way.", "expected": "mixed"},
    # general: small talk and general shopping questions
    {"question": "Who are you and what can you help me with today?", "expected": "general"},
    {"question": "Thanks, that was really helpful and friendly of you.", "expected": "general"},
    {"question": "How does online shopping usually work for first-time buyers?", "expected": "general"},
    {"question": "Can you tell me a fun fact about the ocean?", "expected": "general"},
    {"question": "Good morning, I hope your day is going well.", "expected": "general"},
    {"question": "Help me please?", "expected": "general"},
]


# Cell 3: read command-line options
def read_options() -> argparse.Namespace:
    # Step 1: how many times to ask each question (repeats show whether answers are stable)
    parser = argparse.ArgumentParser(description="Test the LLM router against live Ollama.")
    parser.add_argument("--repeats", type=int, default=1, help="how many times to ask each question")

    # Step 2: read what was typed
    return parser.parse_args()


# Cell 4: confirm Ollama is up and the router model is installed
async def check_ollama_ready() -> None:
    # Step 1: ask Ollama which models it has installed
    async with httpx.AsyncClient(timeout=10) as client:
        response = await client.get(config.OLLAMA_BASE_URL + "/api/tags")

    # Step 2: the router uses config.LANGGRAPH_ROUTER_MODEL, so that model must be installed
    installed = [model["name"] for model in response.json().get("models", [])]

    # Step 3: stop with a clear message if the model is missing
    if config.LANGGRAPH_ROUTER_MODEL not in installed:
        raise RuntimeError(f"Model '{config.LANGGRAPH_ROUTER_MODEL}' is not installed in Ollama")


# Cell 5: ask the real LLM router about one question and record what happened
async def run_one_case(case: dict) -> dict:
    question = case["question"]

    # Step 1: skip questions that production routing would never send to the LLM
    rule_route = classify_question(question)
    reaches_llm = rule_route == "general" and not is_simple_greeting_or_short(question)
    if not reaches_llm:
        return {"question": question, "expected": case["expected"], "skipped": True, "rule_route": rule_route}

    # Step 2: call the real structured-output router and time the call
    started = time.perf_counter()
    decision = await classify_question_with_llm(question)
    seconds = time.perf_counter() - started

    # Step 3: a reason containing the fallback marker means the router did not really choose a route
    fell_back = FALLBACK_MARKER in decision.reason

    # Step 4: return one flat record for the report
    return {
        "question": question,
        "expected": case["expected"],
        "skipped": False,
        "rule_route": rule_route,
        "predicted": decision.route,
        "reason": decision.reason,
        "rag_query": decision.rag_query,
        "mcp_query": decision.mcp_query,
        "fell_back": fell_back,
        "match": decision.route == case["expected"],
        "seconds": seconds,
    }


# Cell 6: run every question the requested number of times, printing progress as it goes
async def run_everything(repeats: int) -> list[dict]:
    # Step 1: one list of records for the whole run
    records: list[dict] = []

    # Step 2: each case, repeated as requested
    for case in CASES:
        for run_number in range(1, repeats + 1):
            record = await run_one_case(case)
            record["run"] = run_number
            records.append(record)
            print_progress(record)
    return records


# Cell 7: one progress line per call, e.g. "[rag ] predicted=rag     ok    1.2s  If my package..."
def print_progress(record: dict) -> None:
    if record["skipped"]:
        print(f"[skip] rules route to '{record['rule_route']}' (LLM not called): {record['question'][:60]}")
        return
    status = "FALLBACK" if record["fell_back"] else ("ok" if record["match"] else "WRONG")
    print(
        f"[{record['expected']:7}] predicted={record['predicted']:8} {status:9} "
        f"{record['seconds']:5.1f}s  {record['question'][:60]}"
    )


# Cell 8: summary numbers for the report
def summarize(records: list[dict]) -> dict:
    # Step 1: keep only calls that really went to the LLM
    live = [record for record in records if not record["skipped"]]
    fallbacks = [record for record in live if record["fell_back"]]

    # Step 2: fallbacks on questions that should not be "general" are the hidden failures
    hidden_failures = [record for record in fallbacks if record["expected"] != "general"]

    # Step 3: accuracy of the model's own choices (fallbacks excluded)
    real_choices = [record for record in live if not record["fell_back"]]
    real_correct = [record for record in real_choices if record["match"]]

    # Step 4: end-to-end accuracy (what the customer gets, fallbacks included)
    correct = [record for record in live if record["match"]]
    seconds = [record["seconds"] for record in live]

    # Step 5: return the numbers in one dict
    return {
        "calls": len(live),
        "skipped": len(records) - len(live),
        "fallbacks": len(fallbacks),
        "fallback_rate": len(fallbacks) / len(live) if live else 0.0,
        "hidden_failures": len(hidden_failures),
        "real_choices": len(real_choices),
        "real_accuracy": len(real_correct) / len(real_choices) if real_choices else 0.0,
        "end_to_end_accuracy": len(correct) / len(live) if live else 0.0,
        "median_seconds": statistics.median(seconds) if seconds else 0.0,
        "max_seconds": max(seconds) if seconds else 0.0,
    }


# Cell 9: markdown helpers (escape pipes so the table stays intact)
def cell(text: str) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


# Cell 10: build the markdown report
def build_summary_section(model_name: str, summary: dict, repeats: int) -> list[str]:
    # Step 1: header facts about this run
    lines = [
        "# LLM Router Live Test Results",
        "",
        f"- Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"- Router model: `{model_name}` via Ollama at `{config.OLLAMA_BASE_URL}`",
        f"- Router temperature: `{config.LANGGRAPH_ROUTER_TEMPERATURE}`",
        f"- Repeats per question: `{repeats}`",
        "",
    ]

    # Step 2: the numbers the user asked for
    lines += [
        "## Summary",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| LLM calls made | {summary['calls']} |",
        f"| Questions skipped (rules route them, LLM not called) | {summary['skipped']} |",
        f"| Fallbacks to 'general' (error or invalid output) | {summary['fallbacks']} ({summary['fallback_rate']:.0%}) |",
        f"| Hidden failures (fell back on a question that is not 'general') | {summary['hidden_failures']} |",
        f"| Accuracy of the model's own choices (fallbacks excluded) | {summary['real_accuracy']:.0%} of {summary['real_choices']} |",
        f"| End-to-end accuracy (fallbacks included) | {summary['end_to_end_accuracy']:.0%} |",
        f"| Median call time | {summary['median_seconds']:.1f}s (max {summary['max_seconds']:.1f}s) |",
        "",
    ]
    return lines


# Cell 11: the per-call table
def build_decision_table(records: list[dict]) -> list[str]:
    # Step 1: header row
    lines = [
        "## Every decision",
        "",
        "| Run | Question | Expected | Rule route | Predicted | Fell back | Match | Seconds | Reason |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    # Step 2: one row per call (skipped questions are listed in the summary count only)
    for record in records:
        if record["skipped"]:
            continue
        lines.append(
            f"| {record['run']} | {cell(record['question'])} | {record['expected']} | {record['rule_route']} | "
            f"{record['predicted']} | {'yes' if record['fell_back'] else 'no'} | "
            f"{'yes' if record['match'] else 'no'} | {record['seconds']:.1f} | {cell(record['reason'])} |"
        )
    lines.append("")
    return lines


# Cell 12: sub-queries for mixed decisions (what each part was sent to)
def build_mixed_section(records: list[dict]) -> list[str]:
    # Step 1: only calls that came back as "mixed" have useful sub-queries
    mixed = [record for record in records if not record["skipped"] and record.get("predicted") == "mixed"]
    if not mixed:
        return []

    # Step 2: one row per mixed decision
    lines = [
        "## Sub-queries for mixed decisions",
        "",
        "| Run | Question | MCP sub-query | RAG sub-query |",
        "|---|---|---|---|",
    ]
    for record in mixed:
        lines.append(
            f"| {record['run']} | {cell(record['question'])} | {cell(record['mcp_query'])} | {cell(record['rag_query'])} |"
        )
    lines.append("")
    return lines


# Cell 13: assemble the whole report
def build_report(model_name: str, records: list[dict], summary: dict, repeats: int) -> str:
    # Step 1: header and summary
    lines = build_summary_section(model_name, summary, repeats)

    # Step 2: every decision and the mixed sub-queries
    lines += build_decision_table(records)
    lines += build_mixed_section(records)

    # Step 3: how to read the numbers
    lines += [
        "## Method notes",
        "",
        "- Expected routes are a human judgment for each question, used only to score the model.",
        "- A fallback is detected from the reason text the router returns (`defaulted to 'general'`).",
        "- The exception type behind a fallback is only written to the service log, not to this report.",
        "- Each question was sent through `classify_question_with_llm` (the same function production uses).",
        "- Keyword rules run first in production. Questions the rules catch are listed as skipped.",
        "",
    ]
    return "\n".join(lines)


# Cell 14: print the summary to the terminal
def print_summary(summary: dict) -> None:
    print("")
    print(f"LLM calls: {summary['calls']}   skipped (rules route them): {summary['skipped']}")
    print(f"Fallbacks to 'general': {summary['fallbacks']} ({summary['fallback_rate']:.0%})")
    print(f"Hidden failures (fell back on a non-general question): {summary['hidden_failures']}")
    print(f"Accuracy of model's own choices: {summary['real_accuracy']:.0%} of {summary['real_choices']}")
    print(f"End-to-end accuracy: {summary['end_to_end_accuracy']:.0%}")
    print(f"Median call time: {summary['median_seconds']:.1f}s")


# Cell 15: main
def main() -> int:
    # Step 1: read options
    options = read_options()

    # Step 2: make sure Ollama and the model are ready; otherwise stop before recording anything
    try:
        asyncio.run(check_ollama_ready())
    except (httpx.HTTPError, RuntimeError) as error:
        print(f"Stopped: {error}")
        return 1

    # Step 3: run every question against the live model
    model_name = config.LANGGRAPH_ROUTER_MODEL
    records = asyncio.run(run_everything(options.repeats))

    # Step 4: summarize and write the report for this model
    summary = summarize(records)
    report_path = report_path_for(model_name)
    report_path.write_text(build_report(model_name, records, summary, options.repeats), encoding="utf-8")
    print_summary(summary)
    print(f"Report written to {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
