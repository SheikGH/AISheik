"""
Phase 10 Unit 8D — acceptance report inventory.

Documentation unit: asserts the acceptance hub exists and keeps non-claim language.
Does not call Ollama, Chroma, or the network. Does not certify production readiness.
"""

from pathlib import Path

from app import config

_DOCS = Path(__file__).resolve().parents[1] / "docs"
_REPORT = _DOCS / "phase10-acceptance-report.md"


def test_acceptance_report_exists_and_indexed():
    assert _REPORT.is_file()
    index = (_DOCS / "README.md").read_text(encoding="utf-8")
    assert "phase10-acceptance-report.md" in index


def test_acceptance_report_non_claim_and_open_risks():
    text = _REPORT.read_text(encoding="utf-8")
    lower = text.lower()
    assert "not" in lower and "production" in lower
    assert "not production-certified" in lower or "not a production go-live" in lower
    assert "Outstanding risks" in text or "outstanding risks" in lower
    assert "**Open**" in text or "| **Open**" in text
    assert "R1" in text and "R11" in text
    assert "Unit 8D" in text or "**8D**" in text


def test_acceptance_report_points_at_unit7_and_canonical_docs():
    text = _REPORT.read_text(encoding="utf-8")
    assert "phase10-unit7-production-verification.md" in text
    assert "phase10-unit5-cost-resource-limits.md" in text
    assert "phase10-unit6-ai-governance.md" in text
    assert "deploy/README.md" in text
    assert "ai-security-architecture.md" in text
    assert "8443" in text
    assert "5006" in text


def test_acceptance_wrap_lists_offline_reverify_command():
    text = _REPORT.read_text(encoding="utf-8")
    assert "test_phase10_unit8d_acceptance_inventory.py" in text
    assert "test_phase10_unit7b_matrix_smoke.py" in text or "Unit 7" in text
    assert "LANGGRAPH_CHECKPOINT_BACKEND" in text or "memory" in text


def test_agent_flags_still_off_for_acceptance_baseline():
    assert config.AGENT_TOOL_EXECUTION_ENABLED is False
    assert config.AGENT_HITL_ENABLED is False
    assert config.AGENT_LIVE_WRITES_ENABLED is False
