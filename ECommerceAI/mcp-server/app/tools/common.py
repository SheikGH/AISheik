"""
Shared helpers for MCP catalog tools.

What this file does:
  1) Builds consistent, safe error payloads (never leaks stack traces or internals)
  2) Maps backend client exceptions into structured MCP tool error responses
  3) Truncates unexpectedly long text fields to keep LLM context compact
"""

# Cell 1: imports
from app.services.exceptions import (
    BackendApiError,
    BackendResponseError,
    BackendTimeoutError,
    BackendUnavailableError,
    BackendValidationError,
)

MAX_DESCRIPTION_CHARS = 500


# Cell 2: safe error response builder (matches design doc Section 5.4)
# Example output: {"error": True, "error_type": "validation_error", "message": "..."}
def build_error_response(error_type: str, message: str) -> dict:
    # Step 1: return a plain dictionary that the LLM and MCP client can inspect cleanly
    return {
        "error": True,
        "error_type": error_type,
        "message": message,
    }


# Cell 3: map backend exceptions to safe, user-facing tool errors
# Order matters: BackendTimeoutError is a subclass of BackendUnavailableError.
def map_backend_error(error: Exception) -> dict:
    # Step 1: timeout (more specific than general connection failure)
    if isinstance(error, BackendTimeoutError):
        return build_error_response(
            "backend_timeout",
            "The store catalog service took too long to respond. Please try again in a moment.",
        )

    # Step 2: backend unreachable / offline
    if isinstance(error, BackendUnavailableError):
        return build_error_response(
            "backend_unavailable",
            "The store catalog service is currently unavailable. Please try again later.",
        )

    # Step 3: backend rejected input parameters (HTTP 400)
    if isinstance(error, BackendValidationError):
        return build_error_response(
            "validation_error",
            "The store catalog rejected the search parameters. Please check your inputs.",
        )

    # Step 4: invalid JSON or unexpected DTO shape
    if isinstance(error, BackendResponseError):
        return build_error_response(
            "backend_error",
            "The store catalog returned an unexpected response format.",
        )

    # Step 5: any other backend HTTP failure
    if isinstance(error, BackendApiError):
        return build_error_response(
            "backend_error",
            "The store catalog service returned an error. Please try again later.",
        )

    # Step 6: unexpected fallback (never expose raw exception text or tracebacks)
    return build_error_response(
        "backend_error",
        "An unexpected error occurred while reading the store catalog.",
    )


# Cell 4: bound long text fields before returning them to the LLM
def truncate_text(text: str | None, max_chars: int = MAX_DESCRIPTION_CHARS) -> str | None:
    # Step 1: preserve None as-is
    if text is None:
        return None

    # Step 2: trim outer whitespace and shorten if it exceeds max_chars
    cleaned = text.strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rstrip() + "..."
