"""
Phase 10 Unit 6A — governance inventory still matches the tree.

Documentation-only unit: asserts inventory facts without changing runtime behavior.
Does not call Ollama, Chroma, or the network.
"""

from pathlib import Path

from app import config


def test_governance_inventory_doc_exists():
    doc = Path(__file__).resolve().parents[1] / "docs" / "phase10-unit6-ai-governance.md"
    assert doc.is_file()
    text = doc.read_text(encoding="utf-8")
    assert "Unit 6A" in text or "6A" in text
    assert "Unit 6D" in text or "6D" in text
    assert "tool_audit.py" in text
    assert "chat_audit.py" in text or "chat_execution" in text
    assert "MANIFEST.json" in text
    assert "DeploymentSecretGuard" in text
    assert "Safe local reset" in text


def test_eval_manifest_prompt_version_pointers_exist():
    manifest = Path(__file__).resolve().parents[1] / "evals" / "datasets" / "MANIFEST.json"
    text = manifest.read_text(encoding="utf-8")
    assert "general_v1@SHOPPING_ASSISTANT_SYSTEM_PROMPT" in text
    assert "rag_v1@GROUNDED_ANSWER_SYSTEM_PROMPT" in text
    assert "mcp_v1@MCP_SHOPPING_ASSISTANT_SYSTEM_PROMPT" in text


def test_agent_execution_flags_stay_off_for_governance_baseline():
    assert config.AGENT_TOOL_EXECUTION_ENABLED is False
    assert config.AGENT_HITL_ENABLED is False
    assert config.AGENT_LIVE_WRITES_ENABLED is False
    assert config.DEPENDENCY_COOLDOWN_ENABLED is False


def test_tool_audit_module_importable():
    from app.security import tool_audit

    assert callable(tool_audit.log_tool_execution)
    assert "success" in tool_audit.TOOL_OUTCOMES
