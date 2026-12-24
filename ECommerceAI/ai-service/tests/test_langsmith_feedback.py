"""
LangSmith feedback helper tests (Unit 4: no Python ownership store).

Never calls the real LangSmith cloud API in these tests.
"""

# Cell 1: imports
import sys

from app.observability import feedback


# Cell 2: empty run id is rejected without contacting LangSmith
def test_feedback_rejects_empty_run_id(monkeypatch):
    monkeypatch.setattr(
        feedback,
        "configure_langsmith",
        lambda: (_ for _ in ()).throw(AssertionError("should not configure")),
    )

    outcome = feedback.submit_run_feedback("", 1.0, user_id="user-1")

    assert outcome == {"accepted": False, "reason": "missing_run"}


# Cell 3: missing verified user is rejected
def test_feedback_rejects_missing_user(monkeypatch):
    monkeypatch.setattr(feedback, "configure_langsmith", lambda: True)
    monkeypatch.setattr(feedback, "is_tracing_enabled", lambda: True)

    outcome = feedback.submit_run_feedback("run-123", 1.0, user_id=None)

    assert outcome == {"accepted": False, "reason": "missing_user"}


# Cell 4: tracing disabled returns False and does not raise
def test_feedback_noop_when_tracing_disabled(monkeypatch):
    monkeypatch.setattr(feedback, "configure_langsmith", lambda: False)
    monkeypatch.setattr(feedback, "is_tracing_enabled", lambda: False)

    outcome = feedback.submit_run_feedback("run-123", 0.8, comment="looks good", user_id="user-1")

    assert outcome == {"accepted": False, "reason": "tracing_off"}


# Cell 5: valid internal user + tracing uploads without any in-memory ownership map
def test_feedback_calls_client_with_verified_user(monkeypatch):
    monkeypatch.setattr(feedback, "configure_langsmith", lambda: True)
    monkeypatch.setattr(feedback, "is_tracing_enabled", lambda: True)

    calls = {}

    class FakeClient:
        def create_feedback(self, **kwargs):
            calls.update(kwargs)

    class FakeLangsmithModule:
        Client = FakeClient

    monkeypatch.setitem(sys.modules, "langsmith", FakeLangsmithModule)

    outcome = feedback.submit_run_feedback(
        "run-abc",
        1.5,  # will be clamped to 1.0
        comment="human pass",
        key="human_review",
        user_id="user-1",
    )

    assert outcome == {"accepted": True, "reason": "ok"}
    assert calls["run_id"] == "run-abc"
    assert calls["score"] == 1.0
    assert calls["key"] == "human_review"
    assert calls["comment"] == "human pass"
    assert calls["feedback_source_info"] == {"user_id": "user-1"}


# Cell 6: Python no longer authorizes via LangSmith metadata (observability only)
def test_feedback_does_not_use_langsmith_metadata_for_authorization(monkeypatch):
    monkeypatch.setattr(feedback, "configure_langsmith", lambda: True)
    monkeypatch.setattr(feedback, "is_tracing_enabled", lambda: True)

    read_calls = {"count": 0}
    create_calls = {"count": 0}

    class FakeClient:
        def read_run(self, run_id):
            read_calls["count"] += 1
            raise AssertionError("metadata ownership lookup must not run")

        def create_feedback(self, **kwargs):
            create_calls["count"] += 1

    class FakeLangsmithModule:
        Client = FakeClient

    monkeypatch.setitem(sys.modules, "langsmith", FakeLangsmithModule)

    outcome = feedback.submit_run_feedback("run-any", 1.0, user_id="user-other")

    assert outcome == {"accepted": True, "reason": "ok"}
    assert read_calls["count"] == 0
    assert create_calls["count"] == 1


# Cell 7: comments with JWT-looking text are redacted
def test_feedback_redacts_secret_like_comment(monkeypatch):
    monkeypatch.setattr(feedback, "configure_langsmith", lambda: True)
    monkeypatch.setattr(feedback, "is_tracing_enabled", lambda: True)

    calls = {}

    class FakeClient:
        def create_feedback(self, **kwargs):
            calls.update(kwargs)

    class FakeLangsmithModule:
        Client = FakeClient

    monkeypatch.setitem(sys.modules, "langsmith", FakeLangsmithModule)

    outcome = feedback.submit_run_feedback(
        "run-abc",
        1.0,
        comment="token Bearer abcdefghijklmnop and ok",
        user_id="user-1",
    )

    assert outcome["accepted"] is True
    assert "Bearer abcdefghijklmnop" not in (calls.get("comment") or "")
    assert "[redacted]" in (calls.get("comment") or "")


# Cell 8: client errors are swallowed and return upload_failed
def test_feedback_handles_client_errors(monkeypatch):
    monkeypatch.setattr(feedback, "configure_langsmith", lambda: True)
    monkeypatch.setattr(feedback, "is_tracing_enabled", lambda: True)

    class BoomClient:
        def create_feedback(self, **kwargs):
            raise RuntimeError("network down")

    class FakeLangsmithModule:
        Client = BoomClient

    monkeypatch.setitem(sys.modules, "langsmith", FakeLangsmithModule)

    outcome = feedback.submit_run_feedback("run-err", 0.0, user_id="user-1")
    assert outcome == {"accepted": False, "reason": "upload_failed"}


# Cell 9: sanitize helper unit check
def test_sanitize_feedback_comment():
    text = feedback.sanitize_feedback_comment("see eyJhbGciOiJIUzI1NiJ9.aaa.bbb please")
    assert "[redacted]" in text
    assert "eyJ" not in text


# Cell 10: in-memory ownership module must be gone
def test_run_ownership_module_removed():
    import importlib.util

    spec = importlib.util.find_spec("app.observability.run_ownership")
    assert spec is None
