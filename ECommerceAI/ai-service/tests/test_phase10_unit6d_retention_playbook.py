"""
Phase 10 Unit 6D — retention / rollback playbook inventory checks.

Documentation unit: no Ollama, Chroma, or network. No purge jobs are enabled.
"""

from pathlib import Path

from app import config


def _governance_doc() -> str:
    doc = Path(__file__).resolve().parents[1] / "docs" / "phase10-unit6-ai-governance.md"
    assert doc.is_file()
    return doc.read_text(encoding="utf-8")


def test_unit6d_playbook_sections_exist():
    text = _governance_doc()
    assert "Unit 6D" in text
    assert "Safe local reset" in text
    assert "langgraph.sqlite" in text
    assert "data/chroma" in text
    assert "Configuration rollback playbook" in text
    assert "DeploymentSecretGuard" in text
    assert "auto-TTL" in text or "auto-TTL purge" in text


def test_default_checkpoint_and_chroma_paths_match_playbook():
    # Playbook cites these learning defaults — keep them aligned with config.
    assert "checkpoints" in str(config.LANGGRAPH_CHECKPOINT_SQLITE_PATH).replace("\\", "/")
    assert str(config.LANGGRAPH_CHECKPOINT_SQLITE_PATH).replace("\\", "/").endswith(
        "langgraph.sqlite"
    )
    assert "chroma" in str(config.CHROMA_DIR).replace("\\", "/").lower()
    assert config.LANGGRAPH_CHECKPOINT_BACKEND in {"sqlite", "memory", "postgres"}


def test_no_automatic_purge_flags_invented():
    assert not hasattr(config, "CHECKPOINT_TTL_DAYS")
    assert not hasattr(config, "CHECKPOINT_AUTO_PURGE")
    assert not hasattr(config, "CHROMA_AUTO_PURGE")
