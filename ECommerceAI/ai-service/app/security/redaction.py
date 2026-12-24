"""
Secret-like text redaction for prompts, feedback, and logs (Phase 4).

Detects pasted Bearer tokens, JWTs, OpenAI-style sk- keys, and LangSmith lsv2_ keys.
Does not attempt broad PII classification — keep patterns tight to avoid false positives.
"""

# Cell 1: imports
import re

# Cell 2: same tight pattern previously used for feedback comments
SECRET_LIKE_PATTERN = re.compile(
    r"(?i)\b(bearer\s+[a-z0-9\-._~+/]+=*|eyJ[a-zA-Z0-9_-]+\.[a-zA-Z0-9_-]+\.[a-zA-Z0-9_-]+|"
    r"sk-[a-zA-Z0-9]{10,}|lsv2_[a-zA-Z0-9_]+)\b"
)

REDACTED_PLACEHOLDER = "[redacted]"


# Cell 3: replace secret-looking spans with a safe placeholder
def redact_secret_like_text(text: str | None) -> str:
    # Step 1: empty input stays empty
    if text is None:
        return ""
    cleaned = str(text)
    if not cleaned:
        return ""

    # Step 2: substitute matches (never log the original secret)
    return SECRET_LIKE_PATTERN.sub(REDACTED_PLACEHOLDER, cleaned)
