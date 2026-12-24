"""
Optional LangSmith feedback helper.

Use from notebooks, scripts, or POST /api/ai/feedback (via ASP.NET BFF).

Rules:
  - Chatbot availability must never depend on feedback upload succeeding.
  - Feedback requires a verified user_id from the internal JWT.
  - Run ownership is authorized by ASP.NET (SQL AiRunOwnerships), not here.
  - LangSmith metadata.user_id is observability-only and is never used for authz.
"""

# Cell 1: imports
import logging
from typing import Literal

from app.observability.langsmith_setup import configure_langsmith, is_tracing_enabled
from app.security.redaction import redact_secret_like_text

logger = logging.getLogger(__name__)


# Cell 1b: map UI thumbs to a 0..1 score
def score_from_rating(rating: Literal["up", "down"]) -> float:
    return 1.0 if rating == "up" else 0.0


# Cell 1c: scrub secret-looking text from optional comments before upload
def sanitize_feedback_comment(comment: str) -> str:
    cleaned = (comment or "").strip()
    if not cleaned:
        return ""
    return redact_secret_like_text(cleaned)


# Cell 2: upload one feedback score for a verified internal JWT principal
# Example: submit_run_feedback(run_id="...", score=1.0, user_id="...", comment="Looks correct")
# Returns: {"accepted": bool, "reason": "ok"|"missing_user"|"missing_run"|"tracing_off"|"upload_failed"}
def submit_run_feedback(
    run_id: str,
    score: float,
    *,
    comment: str = "",
    key: str = "human_review",
    user_id: str | None = None,
) -> dict:
    # Step 1: require a non-empty run id
    cleaned_run_id = (run_id or "").strip()
    if not cleaned_run_id:
        logger.warning("LangSmith feedback skipped: empty run_id")
        return {"accepted": False, "reason": "missing_run"}

    # Step 2: require verified user identity from the internal JWT (never from Angular body)
    cleaned_user = (user_id or "").strip()
    if not cleaned_user:
        logger.warning("LangSmith feedback skipped: missing verified user_id")
        return {"accepted": False, "reason": "missing_user"}

    # Step 3: if tracing/key are not configured, do nothing (chat paths stay independent)
    if not configure_langsmith() or not is_tracing_enabled():
        logger.info("LangSmith feedback skipped: tracing is not enabled")
        return {"accepted": False, "reason": "tracing_off"}

    # Step 4: clamp score and scrub the optional comment
    clamped = max(0.0, min(1.0, float(score)))
    safe_comment = sanitize_feedback_comment(comment)

    # Step 5: create feedback with the installed SDK; never raise to callers for upload issues
    try:
        from langsmith import Client

        client = Client()
        client.create_feedback(
            run_id=cleaned_run_id,
            key=key,
            score=clamped,
            comment=safe_comment or None,
            feedback_source_info={"user_id": cleaned_user},
        )
    except Exception as error:
        logger.warning(
            "LangSmith feedback upload failed (%s); continuing without feedback",
            type(error).__name__,
        )
        return {"accepted": False, "reason": "upload_failed"}

    # Step 6: success (never log secrets; run ids are ok)
    logger.info("LangSmith feedback recorded | key=%s | run_id=%s", key, cleaned_run_id)
    return {"accepted": True, "reason": "ok"}
