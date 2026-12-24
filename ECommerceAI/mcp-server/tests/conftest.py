"""
Shared test helpers for mcp-server.

Uses httpx.MockTransport to mock ASP.NET Core backend HTTP calls cleanly
so unit tests run fast without needing SQL Server or a running API.
"""

# Cell 1: imports
import httpx
import pytest


# Cell 2: replace httpx.AsyncClient with a MockTransport-backed client
# Usage:  fake_backend(lambda request: httpx.Response(200, json={...}))
@pytest.fixture
def fake_backend(monkeypatch):
    real_client = httpx.AsyncClient

    def use_handler(handler):
        # Step 1: inject the fake handler into every httpx.AsyncClient created by backend_client
        def make_fake_client(**kwargs):
            return real_client(transport=httpx.MockTransport(handler), **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", make_fake_client)

    return use_handler
