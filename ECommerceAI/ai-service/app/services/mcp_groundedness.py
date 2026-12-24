"""
Conservative MCP catalog groundedness guard (Phase 8 Unit 2B).

Applies only when the customer asks for live catalog product facts
(products, prices, stock, categories), or when the model answer asserts
those facts. Does not rewrite ordinary conversation or pure order lookups.

If required catalog tools fail, are missing, or return no usable payload,
the customer gets a safe reply instead of invented product facts.
"""

# Cell 1: imports
import logging
import re

from app.services.mcp_client import APPROVED_MCP_TOOLS
from app.services.order_tools import APPROVED_ORDER_TOOLS

logger = logging.getLogger(__name__)

# Safe customer-facing fallback (no invented SKUs, prices, or stock)
MCP_UNGROUNDED_CATALOG_REPLY = (
    "I could not verify live product details from the catalog right now. "
    "Please try again in a moment or browse the catalog directly."
)

# Catalog-intent signals (products / prices / stock / categories — not own-orders)
_CATALOG_INTENT_RE = re.compile(
    r"\b("
    r"available|availability|in\s+stock|out\s+of\s+stock|stock|inventory|"
    r"prices?|pricing|cost|how\s+much|"
    r"categor(?:y|ies)|catalog|browse|"
    r"(?:what|which|list|show|find|search)\s+(?:all\s+)?products|"
    r"product\s+details|product\s+id|product\s*#?\s*\d+|"
    r"laptops?|mobiles?|smartphones?|phones?|headphones?|earbuds?|"
    r"electronics|books?|clothing|apparel|shirts?|jackets?|shoes?|"
    r"tablets?|monitors?|keyboards?|mouse|mice|cameras?|watch(?:es)?"
    r")\b",
    re.IGNORECASE,
)

_CATALOG_FACT_RE = re.compile(
    r"(\$\s?\d+(?:[.,]\d+)?)|"
    r"\b\d+(?:[.,]\d+)?\s*(?:usd|dollars?)\b|"
    r"\b(?:in stock|out of stock|stock(?:\s+quantity)?|units?\s+available)\b",
    re.IGNORECASE,
)

_ORDER_INTENT_RE = re.compile(
    r"\b("
    r"my\s+orders\b|order\s+history|"
    r"(?:show|list|find)\s+(?:me\s+)?(?:my\s+)?orders\b|"
    r"status\s+of\s+(?:my\s+)?order|"
    r"order\s+(?:#|number\s+|id\s+)?\d+"
    r")\b",
    re.IGNORECASE,
)


# Cell 2: intent / claim detectors
def question_needs_catalog_facts(question: str) -> bool:
    # Step 1: empty questions never require catalog facts
    text = (question or "").strip()
    if not text:
        return False

    # Step 2: pure own-order questions are not catalog-intent
    if _ORDER_INTENT_RE.search(text) and not _CATALOG_INTENT_RE.search(text):
        return False

    # Step 3: product / price / stock / category language
    return bool(_CATALOG_INTENT_RE.search(text))


def answer_asserts_catalog_facts(answer: str) -> bool:
    return bool(_CATALOG_FACT_RE.search(answer or ""))


# Cell 3: inspect successful tool payloads (catalog vs order)
def successful_tool_results(
    mcp_results: list[dict] | None,
    allowed_tools: frozenset[str],
) -> list[dict]:
    results: list[dict] = []
    for item in mcp_results or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("tool") or item.get("name") or "")
        if name not in allowed_tools:
            continue
        if not item.get("ok", False):
            continue
        results.append(item)
    return results


def successful_catalog_results(mcp_results: list[dict] | None) -> list[dict]:
    return successful_tool_results(mcp_results, APPROVED_MCP_TOOLS)


def successful_order_results(mcp_results: list[dict] | None) -> list[dict]:
    return successful_tool_results(mcp_results, APPROVED_ORDER_TOOLS)


def evidence_text_from_results(results: list[dict] | None) -> str:
    parts: list[str] = []
    for item in results or []:
        for field in ("raw_text", "content", "data"):
            value = item.get(field)
            if value:
                parts.append(str(value))
    return "\n".join(parts)


def catalog_evidence_text(mcp_results: list[dict] | None) -> str:
    return evidence_text_from_results(successful_catalog_results(mcp_results))


def order_evidence_text(mcp_results: list[dict] | None) -> str:
    return evidence_text_from_results(successful_order_results(mcp_results))


def _money_amounts(text: str) -> list[str]:
    amounts: list[str] = []
    for match in _CATALOG_FACT_RE.finditer(text or ""):
        token = match.group(0)
        if "$" in token or re.search(r"usd|dollar", token, re.I):
            amounts.append(token)
    return amounts


def _number_keys(text: str) -> set[str]:
    # Normalize 2,500.00 / 2500.0 / 2500 into comparable keys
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


def claims_supported_by_evidence(answer: str, evidence: str) -> bool:
    # Step 1: need usable tool evidence text
    if not (evidence or "").strip():
        return False

    evidence_numbers = _number_keys(evidence)

    # Step 2: every money amount in the answer must match a number from tool evidence
    for amount in _money_amounts(answer):
        amount_numbers = _number_keys(amount)
        if not amount_numbers:
            continue
        if amount_numbers.isdisjoint(evidence_numbers):
            return False

    # Step 3: stock wording is allowed when tools returned any usable payload
    return True


def catalog_claims_supported(answer: str, mcp_results: list[dict] | None) -> bool:
    return claims_supported_by_evidence(answer, catalog_evidence_text(mcp_results))


def order_claims_supported(answer: str, mcp_results: list[dict] | None) -> bool:
    return claims_supported_by_evidence(answer, order_evidence_text(mcp_results))


def question_is_order_only(question: str) -> bool:
    text = (question or "").strip()
    if not text:
        return False
    return bool(_ORDER_INTENT_RE.search(text)) and not bool(_CATALOG_INTENT_RE.search(text))


# Cell 4: enforce groundedness for catalog-intent turns
def enforce_mcp_catalog_groundedness(
    question: str,
    answer: str,
    *,
    tools_used: list[str] | None = None,
    mcp_results: list[dict] | None = None,
) -> str:
    """
    Return the original answer, or a safe fallback when catalog facts are ungrounded.

    Does not alter answers for general conversation or order-only questions
    when order tools grounded any money/stock wording.
    """
    cleaned = (answer or "").strip()
    needs_catalog = question_needs_catalog_facts(question)
    asserts_facts = answer_asserts_catalog_facts(cleaned)
    successes = successful_catalog_results(mcp_results)
    order_successes = successful_order_results(mcp_results)

    # Step 1: general / order-only chat with no catalog claims — leave alone
    if not needs_catalog and not asserts_facts:
        return cleaned

    # Step 2: pure order questions — money from successful order tools is allowed
    #   (previously $ totals were mis-labeled as invented catalog facts)
    if question_is_order_only(question) and asserts_facts and order_successes:
        if order_claims_supported(cleaned, mcp_results):
            _ = tools_used
            return cleaned
        logger.info(
            "MCP groundedness | order answer prices not present in order tool evidence; safe fallback"
        )
        return MCP_UNGROUNDED_CATALOG_REPLY

    # Step 3: catalog intent requires at least one successful catalog tool
    if needs_catalog and not successes:
        logger.info(
            "MCP groundedness | catalog intent without successful catalog tools; safe fallback"
        )
        return MCP_UNGROUNDED_CATALOG_REPLY

    # Step 4: invented catalog facts without successful catalog tools
    if asserts_facts and not successes:
        logger.info(
            "MCP groundedness | catalog claims without successful catalog tools; safe fallback"
        )
        return MCP_UNGROUNDED_CATALOG_REPLY

    # Step 5: catalog tools ran, but claimed prices are not in the tool payload
    if asserts_facts and successes and not catalog_claims_supported(cleaned, mcp_results):
        logger.info(
            "MCP groundedness | answer prices not present in tool evidence; safe fallback"
        )
        return MCP_UNGROUNDED_CATALOG_REPLY

    # Step 6: grounded enough to keep
    _ = tools_used  # reserved for logging/metrics callers
    return cleaned
