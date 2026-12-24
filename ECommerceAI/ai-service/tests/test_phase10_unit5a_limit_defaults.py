"""
Phase 10 Unit 5A — documented resource-limit defaults still load.

No behavior change: asserts the current code defaults match the Unit 5A limit map.
Does not call Ollama, Chroma, or the network.
"""

from app import config


def test_deadline_and_timeout_defaults_match_limit_map():
    assert config.OLLAMA_TIMEOUT_SECONDS == 60.0
    assert config.CHAT_DEADLINE_SECONDS == 90.0
    assert config.CHAT_CLEANUP_RESERVE_SECONDS == 5.0
    assert config.CHAT_DEADLINE_SECONDS < 120.0
    assert config.MCP_TIMEOUT_SECONDS == 20.0
    assert config.BACKEND_API_TIMEOUT_SECONDS == 15.0


def test_concurrency_and_size_defaults_match_limit_map():
    assert config.MCP_MAX_INFLIGHT == 2
    assert config.OLLAMA_MAX_INFLIGHT == 2
    assert config.MCP_MAX_TOOL_ROUNDS == 2
    assert config.MAX_CONVERSATION_HISTORY == 40
    assert config.MAX_CONVERSATION_HISTORY_CHARS == 48000
    assert config.RETRIEVAL_TOP_K == 4
    assert config.RETRIEVAL_CANDIDATE_POOL == 20
    assert config.RERANK_CANDIDATES == 10


def test_agent_resource_caps_stay_documented_and_execution_flags_off():
    assert config.AGENT_PLAN_MAX_TASKS == 8
    assert config.AGENT_MAX_TOOL_CALLS == 6
    assert config.AGENT_MAX_WORKFLOW_STEPS == 12
    assert config.AGENT_TOOL_EXECUTION_ENABLED is False
    assert config.AGENT_HITL_ENABLED is False
    assert config.AGENT_LIVE_WRITES_ENABLED is False


def test_dependency_cooldown_defaults_off():
    assert config.DEPENDENCY_COOLDOWN_ENABLED is False


def test_generation_budget_defaults_for_unit_5b():
    assert config.OLLAMA_NUM_PREDICT == 1024
    assert config.OLLAMA_NUM_CTX == 0
