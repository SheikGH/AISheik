"""
LangSmith configuration helpers (Phase B).

These tests never call the real LangSmith cloud API and never need a real API key.
"""

# Cell 1: imports
import logging
import os

import pytest

from app.observability import langsmith_setup

_LANGSMITH_ENV_KEYS = (
    "LANGSMITH_TRACING",
    "LANGSMITH_API_KEY",
    "LANGSMITH_PROJECT",
    "LANGSMITH_ENDPOINT",
    "LANGSMITH_WORKSPACE_ID",
)


# Cell 1b: restore process env after each test so other suites stay unaffected
@pytest.fixture(autouse=True)
def restore_langsmith_env():
    # Step 1: remember the current values
    before = {key: os.environ.get(key) for key in _LANGSMITH_ENV_KEYS}

    # Step 2: run the test
    yield

    # Step 3: put the old values back (or remove keys that were absent)
    for key, value in before.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


# Cell 2: tracing stays off when the config flag is false
def test_tracing_disabled_when_flag_false(monkeypatch):
    # Step 1: pretend the operator left tracing off
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_TRACING", False)
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_API_KEY", "")
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_PROJECT", "ECommerceAI-Development")
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_ENDPOINT", "")
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_WORKSPACE_ID", "")

    # Step 2: configure and read helpers
    enabled = langsmith_setup.configure_langsmith()

    # Step 3: tracing must stay off; chatbot helpers must not require a key
    assert enabled is False
    assert langsmith_setup.wants_tracing() is False
    assert langsmith_setup.is_tracing_enabled() is False
    assert langsmith_setup.has_api_key() is False


# Cell 3: missing API key forces tracing off even when the flag is true
def test_missing_api_key_keeps_tracing_off(monkeypatch, caplog):
    # Step 1: flag on, key empty
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_TRACING", True)
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_API_KEY", "")
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_PROJECT", "ECommerceAI-Development")
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_ENDPOINT", "")
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_WORKSPACE_ID", "")

    # Step 2: configure while capturing warnings
    with caplog.at_level(logging.WARNING):
        enabled = langsmith_setup.configure_langsmith()

    # Step 3: SDK env must be forced off; a clear warning is logged; no exception
    assert enabled is False
    assert langsmith_setup.is_tracing_enabled() is False
    assert langsmith_setup.os.environ.get("LANGSMITH_TRACING") == "false"
    assert any("LANGSMITH_API_KEY is empty" in message for message in caplog.messages)


# Cell 4: flag + key enable tracing and sync safe env vars (key value is never asserted in logs)
def test_tracing_enabled_when_flag_and_key_present(monkeypatch, caplog):
    # Step 1: valid local-learning configuration
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_TRACING", True)
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_API_KEY", "lsv2_pt_test_not_a_real_key")
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_PROJECT", "ECommerceAI-Development")
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_ENDPOINT", "https://api.smith.langchain.com")
    monkeypatch.setattr(langsmith_setup.config, "LANGSMITH_WORKSPACE_ID", "workspace-test")

    # Step 2: configure
    with caplog.at_level(logging.INFO):
        enabled = langsmith_setup.configure_langsmith()

    # Step 3: helpers and env match; logs mention the project but not the raw key
    assert enabled is True
    assert langsmith_setup.is_tracing_enabled() is True
    assert langsmith_setup.os.environ.get("LANGSMITH_TRACING") == "true"
    assert langsmith_setup.os.environ.get("LANGSMITH_PROJECT") == "ECommerceAI-Development"
    assert langsmith_setup.os.environ.get("LANGSMITH_ENDPOINT") == "https://api.smith.langchain.com"
    assert langsmith_setup.os.environ.get("LANGSMITH_WORKSPACE_ID") == "workspace-test"
    assert langsmith_setup.os.environ.get("LANGSMITH_API_KEY") == "lsv2_pt_test_not_a_real_key"
    joined_logs = "\n".join(caplog.messages)
    assert "ECommerceAI-Development" in joined_logs
    assert "privacy_redaction=on" in joined_logs
    assert "lsv2_pt_test_not_a_real_key" not in joined_logs


# Cell 5: safe_metadata drops secret-looking fields
def test_safe_metadata_removes_secrets():
    # Step 1: mix of safe and unsafe keys
    raw = {
        "conversation_id": "c-1",
        "api_key": "secret-value",
        "LANGSMITH_API_KEY": "also-secret",
        "password": "nope",
        "email": "user@example.com",
        "user_id": "11111111-1111-1111-1111-111111111111",
        "ollama_model": "llama3.2:3b",
    }

    # Step 2: clean the dict
    cleaned = langsmith_setup.safe_metadata(raw)

    # Step 3: secrets and email are removed; user_id stays for feedback ownership
    assert cleaned == {
        "conversation_id": "c-1",
        "user_id": "11111111-1111-1111-1111-111111111111",
        "ollama_model": "llama3.2:3b",
    }


# Cell 6: build_run_config keeps conversation_id and never includes secrets
def test_build_run_config_includes_conversation_metadata(monkeypatch):
    # Step 1: stable model names for the assertion
    monkeypatch.setattr(langsmith_setup.config, "OLLAMA_MODEL", "llama3.2:3b")
    monkeypatch.setattr(langsmith_setup.config, "LANGGRAPH_ROUTER_MODEL", "qwen2.5:7b")

    # Step 2: build config for one chat turn
    run_config = langsmith_setup.build_run_config(
        conversation_id="conv-123",
        route="rag",
        tags=["chat"],
    )

    # Step 3: check the shape used by LangChain / LangGraph
    assert run_config["configurable"]["thread_id"] == "conv-123"
    assert run_config["run_name"] == "ecommerce_chat"
    assert "ecommerceai" in run_config["tags"]
    assert "chat" in run_config["tags"]
    assert "route:rag" in run_config["tags"]
    assert run_config["metadata"]["conversation_id"] == "conv-123"
    assert run_config["metadata"]["ollama_model"] == "llama3.2:3b"
    assert "api_key" not in run_config["metadata"]


# Cell 7: package exports stay available for later phases
def test_observability_package_exports():
    # Step 1: import the package surface
    from app import observability

    # Step 2: required helpers must exist
    assert callable(observability.configure_langsmith)
    assert callable(observability.is_tracing_enabled)
    assert callable(observability.build_run_config)
    assert callable(observability.safe_metadata)
    assert callable(observability.redact_trace_payload)
    assert callable(observability.build_privacy_aware_client)
