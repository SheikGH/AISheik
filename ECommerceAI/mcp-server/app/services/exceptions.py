"""
Simple error types for calls to the ASP.NET Core backend API.

Keeping clear error classes lets MCP tools return safe, helpful messages
without ever leaking raw stack traces or internal network details to the LLM.
"""


class BackendApiError(Exception):
    """Generic error returned by the ASP.NET Core backend API."""


class BackendUnavailableError(BackendApiError):
    """Cannot reach the ASP.NET Core backend API (down, refused, or network error)."""


class BackendTimeoutError(BackendUnavailableError):
    """Backend API was reachable but did not respond within the configured timeout."""


class BackendNotFoundError(BackendApiError):
    """Requested resource does not exist (HTTP 404)."""


class BackendValidationError(BackendApiError):
    """Backend API rejected the request parameters (HTTP 400)."""


class BackendResponseError(BackendApiError):
    """Backend API returned invalid JSON or a shape that does not match expected DTOs."""
