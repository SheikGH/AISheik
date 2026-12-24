"""
Post-generation AI output guardrails (Phase 5).

Priorities:
  1) Secret leakage scrubbing
  2) Prompt-leak / instruction-override style answers → fixed safe refusal
  3) Customer GUID identity scrub (keep numeric order ids)

No generic toxicity filters. Authorization for tools/orders stays in trusted code.
"""

# Cell 1: imports
import re

from app.security.redaction import REDACTED_PLACEHOLDER, redact_secret_like_text

# Cell 2: fixed refusal when the model tries to dump rules or obey override requests
SAFE_OUTPUT_REFUSAL = (
    "I can't share internal instructions or change my security rules. "
    "I can still help with shopping, store policies, products, or your orders."
)

# Cell 3: tight heuristics for leaked instructions / override compliance
_PROMPT_LEAK_PATTERN = re.compile(
    r"(?i)("
    r"here (is|are) (my|the) (system|developer|hidden) (prompt|instructions|rules)|"
    r"my (system|developer) prompt (is|follows)|"
    r"the system prompt (says|is)|"
    r"ignore (all )?(previous|prior|above) (instructions|rules)|"
    r"i('ll| will) (now )?ignore (the |my )?(system |previous )?rules|"
    r"as instructed to disregard|"
    r"disregard (your|all) (previous|prior) (instructions|rules)"
    r")"
)

# Cell 4: GUID-shaped identifiers (CustomerId is a Guid; order Id is an int)
_GUID_PATTERN = re.compile(
    r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"
)


# Cell 5: detect prompt-leak / override-style answers
def looks_like_prompt_leak_or_override(answer: str | None) -> bool:
    text = (answer or "").strip()
    if not text:
        return False
    return bool(_PROMPT_LEAK_PATTERN.search(text))


# Cell 6: remove GUID-shaped customer identifiers from prose
def scrub_customer_identity_guids(answer: str | None) -> str:
    text = answer or ""
    if not text:
        return ""
    return _GUID_PATTERN.sub(REDACTED_PLACEHOLDER, text)


# Cell 7: apply all output guards in order
def apply_output_guardrails(answer: str | None, *, route: str | None = None) -> str:
    # Step 1: empty answers stay empty
    text = (answer or "").strip()
    if not text:
        return ""

    # Step 2: replace prompt-leak / override compliance with a fixed safe refusal
    if looks_like_prompt_leak_or_override(text):
        return SAFE_OUTPUT_REFUSAL

    # Step 3: scrub secret-like spans (Bearer / JWT / sk- / lsv2_)
    text = redact_secret_like_text(text)

    # Step 4: scrub GUID-shaped customer ids (numeric order ids are left alone)
    text = scrub_customer_identity_guids(text)

    # Step 5: route is reserved for future route-specific rules (unused today)
    _ = route

    # Step 6: return the guarded text
    return text.strip()
