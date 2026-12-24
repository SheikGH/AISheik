"""
Phase 10 Unit 7C — operator runbook inventory.

Documentation unit: asserts the runbook sections exist. No Ollama/network.
Does not claim production readiness or that live smoke was executed.
"""

from pathlib import Path

from app import config


def test_unit7c_runbook_sections_exist():
    doc = Path(__file__).resolve().parents[1] / "docs" / "phase10-unit7-production-verification.md"
    text = doc.read_text(encoding="utf-8")
    assert "Unit 7C" in text or "Operator runbook" in text
    assert "Optional live smoke checklist" in text
    assert "Windows" in text
    assert "Docker Staging" in text or "8443" in text
    assert "localhost:5006" in text
    assert "test_phase10_unit7b_matrix_smoke.py" in text
    assert "AiServiceClientFailure" in text or "AiServiceClientFailureTests" in text
    assert "production-readiness" in text.lower() or "Production readiness" in text
    assert "AGENT_LIVE_WRITES_ENABLED" in text or "live writes" in text.lower()


def test_runbook_points_at_manual_testing_and_deploy_docs():
    docs = Path(__file__).resolve().parents[1] / "docs"
    text = (docs / "phase10-unit7-production-verification.md").read_text(encoding="utf-8")
    assert "manual-testing.md" in text
    assert "deploy/README.md" in text
    assert (docs / "learning" / "manual-testing.md").is_file()


def test_agent_flags_still_off_for_runbook_baseline():
    assert config.AGENT_TOOL_EXECUTION_ENABLED is False
    assert config.AGENT_HITL_ENABLED is False
    assert config.AGENT_LIVE_WRITES_ENABLED is False
