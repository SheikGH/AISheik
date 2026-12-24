"""
Phase 10 Unit 7A — verification matrix inventory.

Documentation only: asserts the matrix doc exists and keeps the honesty rules.
Does not call Ollama, Chroma, or the network. Does not claim production readiness.
"""

from pathlib import Path

from app import config


def test_unit7a_verification_matrix_doc_exists():
    doc = Path(__file__).resolve().parents[1] / "docs" / "phase10-unit7-production-verification.md"
    assert doc.is_file()
    text = doc.read_text(encoding="utf-8")
    assert "Unit 7A" in text
    assert "Offline verified" in text
    assert "Optional live" in text
    assert "production-ready" in text.lower() or "Production readiness" in text
    assert "Not claimed" in text
    assert "Gap / later" in text or "Unit 7B" in text
    assert "OLLAMA_MAX_INFLIGHT" in text or "busy" in text.lower()
    assert "test_reliability_unit4.py" in text


def test_agent_flags_remain_off_in_unit7_baseline():
    assert config.AGENT_TOOL_EXECUTION_ENABLED is False
    assert config.AGENT_HITL_ENABLED is False
    assert config.AGENT_LIVE_WRITES_ENABLED is False


def test_matrix_points_at_phase8_reliability_hub():
    docs = Path(__file__).resolve().parents[1] / "docs"
    unit7 = (docs / "phase10-unit7-production-verification.md").read_text(encoding="utf-8")
    assert "phase8-quality-reliability-verification.md" in unit7
    assert (docs / "phase8-quality-reliability-verification.md").is_file()
