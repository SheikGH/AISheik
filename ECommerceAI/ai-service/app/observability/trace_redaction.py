"""
Privacy-aware LangSmith trace redaction (Phase 6).

Scrubs secrets, light PII, and GUID-shaped customer ids from run payloads
before upload. Observability ids (user_id / conversation_id) are preserved.
"""

# Cell 1: imports
import re
from typing import Any

from app.security.redaction import REDACTED_PLACEHOLDER, redact_secret_like_text

# Cell 2: tight PII / identity patterns (avoid broad false positives)
_EMAIL_PATTERN = re.compile(r"(?i)\b[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}\b")
_PHONE_PATTERN = re.compile(r"(?<!\w)(?:\+?\d[\d\-().\s]{8,}\d)")
_GUID_PATTERN = re.compile(
    r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"
)

# Cell 3: keys whose GUID values stay (observability / threading — not authz)
_PRESERVE_GUID_KEYS = frozenset(
    {
        "user_id",
        "conversation_id",
        "thread_id",
        "run_id",
        "langsmith_run_id",
        "id",
    }
)

# Cell 4: metadata / payload keys that must never leave the machine
_SENSITIVE_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "password",
        "secret",
        "token",
        "access_token",
        "refresh_token",
        "admin_api_key",
        "x-admin-key",
        "langsmith_api_key",
        "internal_ai_jwt_key",
        "internal_ai_jwt",
        "jwt",
        "bearer",
        "cookie",
        "credential",
        "credentials",
        "email",
        "full_name",
        "phone",
    }
)

# Cell 5: keep trace payloads readable while capping egress size
_MAX_STRING_CHARS = 4000


# Cell 6: normalize a dict key for sensitive-key checks
def _normalize_key(key: Any) -> str:
    return str(key).strip().lower().replace(" ", "_")


# Cell 7: drop keys that look like credentials or contact fields
def _is_sensitive_key(key: Any) -> bool:
    key_text = _normalize_key(key)
    if key_text in _SENSITIVE_KEYS:
        return True
    if "api_key" in key_text:
        return True
    if key_text.endswith("_token") or key_text.endswith("_secret"):
        return True
    if key_text in {"authorization", "cookie"}:
        return True
    return False


# Cell 8: scrub one string for secrets / light PII / optional GUIDs
def redact_trace_text(text: str | None, *, preserve_guids: bool = False) -> str:
    # Step 1: empty stays empty
    if text is None:
        return ""
    cleaned = str(text)
    if not cleaned:
        return ""

    # Step 2: temporarily park preserved GUID spans so phone regex cannot eat them
    preserved: list[str] = []
    if preserve_guids:
        def _park_guid(match: re.Match[str]) -> str:
            preserved.append(match.group(0))
            return f"__KEEP_GUID_{len(preserved) - 1}__"

        cleaned = _GUID_PATTERN.sub(_park_guid, cleaned)

    # Step 3: secret-like spans (Bearer / JWT / sk- / lsv2_)
    cleaned = redact_secret_like_text(cleaned)

    # Step 4: light contact PII
    cleaned = _EMAIL_PATTERN.sub(REDACTED_PLACEHOLDER, cleaned)
    cleaned = _PHONE_PATTERN.sub(REDACTED_PLACEHOLDER, cleaned)

    # Step 5: GUID-shaped customer ids (skip observability id fields)
    if preserve_guids:
        for index, guid in enumerate(preserved):
            cleaned = cleaned.replace(f"__KEEP_GUID_{index}__", guid)
    else:
        cleaned = _GUID_PATTERN.sub(REDACTED_PLACEHOLDER, cleaned)

    # Step 6: truncate oversized blobs (tool dumps / long prompts)
    if len(cleaned) > _MAX_STRING_CHARS:
        cleaned = cleaned[:_MAX_STRING_CHARS] + "...[truncated]"

    # Step 7: return scrubbed text
    return cleaned


# Cell 9: walk nested values and scrub strings
def redact_trace_value(value: Any, *, parent_key: str | None = None) -> Any:
    # Step 1: strings
    if isinstance(value, str):
        preserve = _normalize_key(parent_key) in _PRESERVE_GUID_KEYS if parent_key else False
        return redact_trace_text(value, preserve_guids=preserve)

    # Step 2: lists / tuples
    if isinstance(value, list):
        return [redact_trace_value(item, parent_key=parent_key) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_trace_value(item, parent_key=parent_key) for item in value)

    # Step 3: nested dicts (drop sensitive keys, scrub the rest)
    if isinstance(value, dict):
        return redact_trace_payload(value)

    # Step 4: leave numbers / bools / None alone
    return value


# Cell 10: LangSmith Client anonymizer / hide_* entrypoint (dict in → dict out)
def redact_trace_payload(payload: dict | None) -> dict:
    """
    Scrub a run inputs / outputs / metadata / error wrapper dict before upload.
    Never raises — on unexpected shapes, return a safe empty dict.
    """
    # Step 1: nothing to scrub
    if not payload:
        return {}
    if not isinstance(payload, dict):
        try:
            return {"value": redact_trace_value(payload)}
        except Exception:
            return {}

    # Step 2: copy only non-sensitive keys and scrub values
    cleaned: dict[str, Any] = {}
    try:
        for key, value in payload.items():
            if _is_sensitive_key(key):
                continue
            cleaned[str(key)] = redact_trace_value(value, parent_key=str(key))
    except Exception:
        # Step 3: never break tracing / chat — drop the payload rather than leak
        return {}

    # Step 4: return the privacy-aware copy
    return cleaned


# Cell 11: @traceable process_outputs helper (may receive a non-dict return value)
def process_traceable_outputs(outputs: Any) -> dict:
    # Step 1: dict outputs reuse the shared payload scrubber
    if isinstance(outputs, dict):
        return redact_trace_payload(outputs)

    # Step 2: wrap lists / scalars so LangSmith still gets a dict after redaction
    return {"output": redact_trace_value(outputs)}
