"""Simple error types for Ollama calls and knowledge-file loading.

Error categories are internal log labels. They are not returned to the browser.
"""

from contextvars import ContextVar

# Route chosen for this chat turn, kept long enough for the HTTP error log.
_chat_route: ContextVar[str | None] = ContextVar("ai_error_route", default=None)


class OllamaServiceError(Exception):
    """Generic Ollama problem."""


class OllamaConnectionError(OllamaServiceError):
    """Cannot reach Ollama (down / timeout)."""


class OllamaTimeoutError(OllamaConnectionError):
    """Ollama is reachable but did not answer in time (a kind of connection error)."""


class OllamaBusyError(OllamaConnectionError):
    """Too many concurrent chat turns are already using Ollama in this process."""


class OllamaModelNotFoundError(OllamaServiceError):
    """Configured model is not installed."""

class KnowledgeError(Exception):
    """The knowledge files cannot be prepared (bad folder, or bad chunk settings)."""


class KnowledgeDirectoryError(KnowledgeError):
    """The FAQ folder is missing or is not a folder."""


class VectorStoreError(Exception):
    """ChromaDB could not open, read, save, search or delete chunks."""


class VectorIndexOutdatedError(VectorStoreError):
    """The stored index uses the old distance metric and must be rebuilt (controlled reindex)."""


class McpServiceError(Exception):
    """Generic error while communicating with the MCP server or executing an MCP tool."""


class McpUnavailableError(McpServiceError):
    """The MCP server is disabled, missing, timed out, or could not be started."""


class ChatDeadlineExceeded(Exception):
    """The total Python chat deadline was reached before the turn finished."""


class ClientDisconnectedError(Exception):
    """The HTTP client disconnected while the chat turn was still running."""


def remember_chat_route(route: str | None) -> None:
    """Remember the graph route so a later error log can name it. Pass None to clear."""
    cleaned = (route or "").strip()
    _chat_route.set(cleaned or None)


def current_chat_route() -> str:
    """Return the remembered route, or '-' when this failure happened before routing."""
    return _chat_route.get() or "-"


def classify_ai_error(error: BaseException) -> str:
    """
    Map an exception to one internal category.

    More specific types are checked before their parent types.
    The category is for logs. Callers keep the existing HTTP sentence.
    """
    # Local imports avoid a cycle with the checkpointer and the graph workflow.
    from app.graph.checkpointer import CheckpointerInitError

    if isinstance(error, ChatDeadlineExceeded):
        return "request_deadline"
    if isinstance(error, ClientDisconnectedError):
        return "client_cancelled"
    if isinstance(error, OllamaModelNotFoundError):
        return "model_missing"
    if isinstance(error, OllamaTimeoutError):
        return "model_timeout"
    if isinstance(error, OllamaBusyError):
        return "model_unavailable"
    if isinstance(error, OllamaConnectionError):
        return "model_unavailable"
    if isinstance(error, OllamaServiceError):
        return "model_generation_failure"
    if isinstance(error, VectorIndexOutdatedError):
        return "vector_index_outdated"
    if isinstance(error, VectorStoreError):
        return "rag_failure"
    if isinstance(error, McpServiceError):
        return "mcp_failure"
    if isinstance(error, PermissionError):
        return "authorization"
    if isinstance(error, ValueError):
        return "validation"
    if isinstance(error, CheckpointerInitError):
        return "checkpoint_failure"
    return "unexpected"
