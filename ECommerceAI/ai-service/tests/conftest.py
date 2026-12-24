"""
Shared test helpers (notebook style).

No real Ollama is needed:
  - API tests replace the Ollama functions with fake ones (monkeypatch).
  - Ollama HTTP tests use httpx.MockTransport (a fake network).
"""

# Cell 1: imports
import httpx
import pytest
from fastapi.testclient import TestClient

from app.graph.checkpointer import shutdown_checkpointer
from app.graph.thread_locks import reset_thread_locks_for_tests
from app.graph.workflow import reset_checkpointer
from app.main import app
from app.observability.ollama_concurrency import reset_ollama_chat_semaphore_for_tests
from app.services.mcp_client import reset_mcp_semaphore_for_tests
from tests.auth_helpers import auth_header_admin, auth_header_service, auth_header_user, configure_internal_jwt


# Cell 1a: pytest always uses memory checkpointer (never the shared sqlite learning file)
@pytest.fixture(autouse=True)
def force_memory_checkpointer(monkeypatch):
    monkeypatch.setattr("app.config.LANGGRAPH_CHECKPOINT_BACKEND", "memory")


# Cell 1b: reset the in-memory LangGraph checkpointer before every test for clean isolation
@pytest.fixture(autouse=True)
async def reset_langgraph_memory():
    await shutdown_checkpointer()
    reset_checkpointer()
    yield
    await shutdown_checkpointer()
    reset_checkpointer()


# Cell 1c: every API test trusts the same internal JWT key as the local backend
@pytest.fixture(autouse=True)
def enable_internal_jwt(monkeypatch):
    configure_internal_jwt(monkeypatch)


# Cell 1d: reset Unit 4 / Unit 5C process-local gates between tests
@pytest.fixture(autouse=True)
def reset_unit4_gates():
    reset_thread_locks_for_tests()
    reset_mcp_semaphore_for_tests()
    reset_ollama_chat_semaphore_for_tests()
    yield
    reset_thread_locks_for_tests()
    reset_mcp_semaphore_for_tests()
    reset_ollama_chat_semaphore_for_tests()


# Cell 2: small wrapper that adds default Authorization headers to every call
class HeaderClient:
    def __init__(self, inner: TestClient, default_headers: dict | None = None):
        self._inner = inner
        self._default_headers = default_headers or {}

    def _merge(self, headers: dict | None) -> dict:
        merged = dict(self._default_headers)
        if headers:
            merged.update(headers)
        return merged

    def request(self, method: str, url: str, **kwargs):
        kwargs["headers"] = self._merge(kwargs.get("headers"))
        return self._inner.request(method, url, **kwargs)

    def get(self, url: str, **kwargs):
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs):
        return self.request("POST", url, **kwargs)

    def delete(self, url: str, **kwargs):
        return self.request("DELETE", url, **kwargs)

    def put(self, url: str, **kwargs):
        return self.request("PUT", url, **kwargs)


# Cell 3: default API client = authenticated User (covers chat / ask / models)
@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield HeaderClient(test_client, auth_header_user())


# Cell 3b: admin client for knowledge ingest/delete/status/documents
@pytest.fixture
def admin_client():
    with TestClient(app) as test_client:
        yield HeaderClient(test_client, auth_header_admin())


# Cell 3c: service client for health probes
@pytest.fixture
def service_client():
    with TestClient(app) as test_client:
        yield HeaderClient(test_client, auth_header_service())


# Cell 3d: raw client with no Authorization (auth-negative tests)
@pytest.fixture
def anonymous_client():
    with TestClient(app) as test_client:
        yield test_client


# Cell 4: send every Ollama HTTP call to a fake handler
# Usage:  fake_ollama(lambda request: httpx.Response(200, json={...}))
@pytest.fixture
def fake_ollama(monkeypatch):
    real_client = httpx.AsyncClient

    def use_handler(handler):
        # Step 1: replace httpx.AsyncClient with one that uses the fake handler
        def make_fake_client(**kwargs):
            return real_client(transport=httpx.MockTransport(handler), **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", make_fake_client)

    return use_handler
