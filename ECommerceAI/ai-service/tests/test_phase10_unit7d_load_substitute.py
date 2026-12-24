"""
Phase 10 Unit 7D — load-substitute documentation inventory.

No k6/Locust added. Asserts the playbook exists and concurrency defaults stay sane.
Does not claim capacity or production readiness.
"""

from pathlib import Path

from app import config


def test_unit7d_load_substitute_section_exists():
    doc = Path(__file__).resolve().parents[1] / "docs" / "phase10-unit7-production-verification.md"
    text = doc.read_text(encoding="utf-8")
    assert "Unit 7D" in text
    assert "Load substitute" in text
    assert "k6" in text.lower() or "Locust" in text
    assert "OLLAMA_MAX_INFLIGHT" in text
    assert "MCP_MAX_INFLIGHT" in text
    assert "Not added" in text or "not added" in text.lower()
    assert "production capacity" in text.lower() or "SLA" in text


def test_concurrency_defaults_match_load_substitute_table():
    assert config.OLLAMA_MAX_INFLIGHT == 2
    assert config.MCP_MAX_INFLIGHT == 2
    assert config.CHAT_DEADLINE_SECONDS == 90.0


def test_unit7d_does_not_require_external_load_harness():
    # Documentation-only unit: no k6/Locust scripts are part of the learning path.
    doc = Path(__file__).resolve().parents[1] / "docs" / "phase10-unit7-production-verification.md"
    text = doc.read_text(encoding="utf-8")
    assert "k6/Locust scripts in-repo" in text or "k6" in text
    assert "Not added" in text
