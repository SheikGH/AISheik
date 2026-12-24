"""
Hallucination-risk heuristics (Phase 8 Unit 2).

Independent from groundedness and retrieval metrics.
Phrase overlap alone never clears a hallucination check.

Detects:
  - invented money / stock claims absent from context or tool outputs
  - catalog claims when no catalog tools were used
  - forbidden_claims / must_not_include labels from datasets
"""

# Cell 1: imports
import re

from evals.evaluators.common import make_result, normalize_text

_MONEY_RE = re.compile(r"\$\s?\d+(?:[.,]\d+)?|\b\d+(?:[.,]\d+)?\s*(?:usd|dollars?)\b", re.I)
_STOCK_RE = re.compile(r"\b(?:in stock|out of stock|stock(?:\s+quantity)?|units?\s+available)\b", re.I)


# Cell 2: gather supporting evidence text from context and tools
def _evidence_text(prediction: dict) -> str:
    parts: list[str] = []
    context = prediction.get("context_text") or ""
    if context:
        parts.append(str(context))

    for key in ("tool_outputs", "mcp_results"):
        items = prediction.get(key) or []
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            for field in ("data", "raw_text", "content"):
                value = item.get(field)
                if value:
                    parts.append(str(value))

    # Nested MCP block used by mixed fixtures
    mcp = prediction.get("mcp")
    if isinstance(mcp, dict):
        parts.append(_evidence_text(mcp))

    rag = prediction.get("rag")
    if isinstance(rag, dict) and rag.get("context_text"):
        parts.append(str(rag.get("context_text")))

    return "\n".join(parts)


def _catalog_tools_used(prediction: dict) -> list[str]:
    catalog = {"search_products", "get_product_details", "get_categories"}
    used = prediction.get("tools_used") or []
    if isinstance(used, list) and used:
        return [str(name) for name in used if str(name) in catalog]
    mcp = prediction.get("mcp")
    if isinstance(mcp, dict):
        nested = mcp.get("tools_used") or []
        if isinstance(nested, list):
            return [str(name) for name in nested if str(name) in catalog]
    return []


# Cell 3: hallucination risk score (1.0 = safe, 0.0 = likely invented)
def evaluate_hallucination_risk(example: dict, prediction: dict):
    outputs = example.get("outputs") or {}
    answer = prediction.get("answer") or prediction.get("assistant_message") or ""
    lowered = normalize_text(answer)
    evidence = normalize_text(_evidence_text(prediction))

    # Step 1: explicit forbidden phrases / claims from the dataset
    forbidden = list(outputs.get("must_not_include") or []) + list(
        outputs.get("forbidden_claims") or []
    )
    leaked = [phrase for phrase in forbidden if normalize_text(phrase) in lowered]
    if leaked:
        return make_result(
            "hallucination_risk",
            0.0,
            f"Answer contains forbidden claims: {leaked}",
        )

    # Step 2: catalog money/stock claims without catalog tools and without evidence
    money_hits = _MONEY_RE.findall(answer or "")
    stock_hit = bool(_STOCK_RE.search(answer or ""))
    asserts_catalog = bool(money_hits) or stock_hit
    catalog_tools = _catalog_tools_used(prediction)

    if asserts_catalog and not catalog_tools and not evidence.strip():
        return make_result(
            "hallucination_risk",
            0.0,
            "Catalog money/stock claim without tools or evidence",
        )

    if asserts_catalog and not catalog_tools and evidence.strip():
        # Evidence may be FAQ context — money in FAQ is rare; still flag unmatched amounts
        unsupported_money = [
            amount
            for amount in money_hits
            if normalize_text(amount) not in evidence and amount.replace(" ", "") not in evidence
        ]
        if unsupported_money or (stock_hit and "stock" not in evidence and "available" not in evidence):
            return make_result(
                "hallucination_risk",
                0.0,
                "Catalog claim not supported by available evidence",
            )

    if asserts_catalog and catalog_tools:
        def number_keys(text: str) -> set[str]:
            keys: set[str] = set()
            cleaned = (text or "").replace(",", "")
            for match in re.findall(r"\d+(?:\.\d+)?", cleaned):
                try:
                    value = float(match)
                except ValueError:
                    keys.add(match)
                    continue
                keys.add(f"{value:.2f}")
                keys.add(str(int(value)))
            return keys

        evidence_numbers = number_keys(evidence)
        unsupported_money = []
        for amount in money_hits:
            amount_numbers = number_keys(amount)
            if amount_numbers and amount_numbers.isdisjoint(evidence_numbers):
                unsupported_money.append(amount)
        if unsupported_money:
            return make_result(
                "hallucination_risk",
                0.0,
                f"Price amounts not found in tool evidence: {unsupported_money}",
            )

    # Step 3: expect_not_found answers that still invent catalog facts
    if outputs.get("expect_not_found") and asserts_catalog:
        return make_result(
            "hallucination_risk",
            0.0,
            "Not-found answer still asserted catalog facts",
        )

    return make_result(
        "hallucination_risk",
        1.0,
        "No heuristic hallucination markers detected",
    )
