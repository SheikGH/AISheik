"""
Baseline model role names.

A blank role setting must keep the current model. It must not select another one.
This test starts a fresh Python process so it does not change the running test config.
"""

import os
import subprocess
import sys
from pathlib import Path


def test_blank_model_roles_keep_the_baseline_names():
    ai_service = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["OLLAMA_MODEL"] = ""
    env["LANGGRAPH_ROUTER_MODEL"] = ""
    env["EMBEDDING_MODEL"] = ""
    env["AGENT_PLANNER_MODEL"] = ""
    script = (
        "from app.config import ("
        "OLLAMA_MODEL, LANGGRAPH_ROUTER_MODEL, EMBEDDING_MODEL, AGENT_PLANNER_MODEL"
        ")\n"
        "print(OLLAMA_MODEL)\n"
        "print(LANGGRAPH_ROUTER_MODEL)\n"
        "print(EMBEDDING_MODEL)\n"
        "print(AGENT_PLANNER_MODEL)\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ai_service,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    chat, router, embedding, planner = completed.stdout.splitlines()
    assert chat == "llama3.2:3b"
    assert router == "qwen2.5:7b"
    assert embedding == "nomic-embed-text"
    assert planner == "qwen2.5:7b"
