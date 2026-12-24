"""
AI endpoints (read top to bottom, like a notebook):

  GET  /api/ai/health              -> is the AI service and Ollama working? (internal token)
  POST /api/ai/chat                -> send a message, get an answer (User/Admin)
  POST /api/ai/approvals/decision  -> approve/reject a paused HITL action (User/Admin)
  POST /api/ai/feedback            -> thumbs-up/down for a LangSmith run id (User/Admin)
  GET  /api/ai/models              -> which models are installed in Ollama? (User/Admin)

All routes require the internal JWT minted by ASP.NET Core.
"""

# Cell 1: imports and setup
import logging

from fastapi import APIRouter, Header, HTTPException, Request

from app import config
from app.auth.internal_jwt import require_internal_principal, require_user_or_admin
from app.models.schemas import (
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    ChatRequest,
    ChatResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    ModelsResponse,
)
from app.observability.feedback import score_from_rating, submit_run_feedback
from app.observability.request_guards import await_unless_disconnected
from app.graph.workflow import CheckpointOwnershipError
from app.services.chat_service import run_approval_decision, run_chat
from app.services.exceptions import (
    ChatDeadlineExceeded,
    ClientDisconnectedError,
    OllamaBusyError,
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaServiceError,
    OllamaTimeoutError,
    classify_ai_error,
    current_chat_route,
)
from app.services.ollama_service import assess_model_readiness, get_installed_models, read_installed_model_names

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/ai", tags=["ai"])


# Cell 2: health endpoint (any valid internal token, including the backend service principal)
@router.get("/health", response_model=HealthResponse)
async def health(
    authorization: str | None = Header(default=None),
    x_correlation_id: str | None = Header(default=None),
):
    principal = require_internal_principal(authorization, x_correlation_id)

    # Step 1: read the installed-model list. This does not generate text or pull a model.
    installed_names = await read_installed_model_names()
    readiness = assess_model_readiness(installed_names)
    roles = readiness["model_readiness"]
    role_summary = " ".join(f"{role}={item['status']}" for role, item in roles.items())

    # Step 2: ok only when Ollama is up and the chat model is installed
    if readiness["status"] == "ok":
        logger.info("Health OK | subject=%s | %s", principal.subject, role_summary)
    else:
        logger.warning(
            "Health degraded | subject=%s | ollama=%s | %s",
            principal.subject,
            readiness["ollama_status"],
            role_summary,
        )
    return HealthResponse(**readiness)


# Cell 3: chat endpoint
@router.post("/chat", response_model=ChatResponse)
async def chat(
    http_request: Request,
    request: ChatRequest,
    authorization: str | None = Header(default=None),
    x_correlation_id: str | None = Header(default=None),
):
    principal = require_user_or_admin(authorization, x_correlation_id)

    # Step 1: run one chat turn; poll ASGI disconnect (BFF abort does not auto-cancel Python)
    try:
        result = await await_unless_disconnected(
            http_request,
            run_chat(request, principal=principal, authorization=authorization),
        )
    except CheckpointOwnershipError as error:
        logger.warning(
            "Chat forbidden | category=%s correlation=%s route=%s",
            classify_ai_error(error),
            principal.correlation_id,
            current_chat_route(),
        )
        raise HTTPException(status_code=403, detail=str(error)) from error
    except ValueError as error:
        logger.warning(
            "Chat rejected | category=%s correlation=%s route=%s",
            classify_ai_error(error),
            principal.correlation_id,
            current_chat_route(),
        )
        raise HTTPException(status_code=400, detail=str(error)) from error
    except ChatDeadlineExceeded as error:
        logger.warning(
            "Chat deadline exceeded | category=%s correlation=%s route=%s",
            classify_ai_error(error),
            principal.correlation_id,
            current_chat_route(),
        )
        raise HTTPException(
            status_code=504,
            detail="The chat request timed out before a complete answer was ready.",
        )
    except ClientDisconnectedError as error:
        # 499 = client closed request (nginx convention); log only — no body required by browsers
        logger.info(
            "Chat cancelled: client disconnected | category=%s correlation=%s route=%s",
            classify_ai_error(error),
            principal.correlation_id,
            current_chat_route(),
        )
        raise HTTPException(status_code=499, detail="Client disconnected.")
    # Step 2: turn known problems into clear HTTP errors
    except OllamaModelNotFoundError as error:
        logger.error(
            "Model not found: %s | category=%s correlation=%s route=%s",
            config.OLLAMA_MODEL,
            classify_ai_error(error),
            principal.correlation_id,
            current_chat_route(),
        )
        raise HTTPException(status_code=404, detail="Configured model is not available in Ollama.")
    except OllamaTimeoutError as error:
        logger.error(
            "Ollama timed out during chat | category=%s correlation=%s route=%s",
            classify_ai_error(error),
            principal.correlation_id,
            current_chat_route(),
        )
        raise HTTPException(
            status_code=503,
            detail="Ollama took too long to answer. Please try again in a moment.",
        )
    except OllamaBusyError as error:
        logger.warning(
            "Ollama busy during chat | category=%s correlation=%s route=%s",
            classify_ai_error(error),
            principal.correlation_id,
            current_chat_route(),
        )
        raise HTTPException(
            status_code=503,
            detail="The AI model is busy. Please try again in a moment.",
        )
    except OllamaConnectionError as error:
        logger.error(
            "Ollama unavailable during chat | category=%s correlation=%s route=%s",
            classify_ai_error(error),
            principal.correlation_id,
            current_chat_route(),
        )
        raise HTTPException(status_code=503, detail="Ollama is unavailable. Ensure it is running locally.")
    except OllamaServiceError as error:
        logger.error(
            "Ollama chat failed | category=%s correlation=%s route=%s",
            classify_ai_error(error),
            principal.correlation_id,
            current_chat_route(),
        )
        raise HTTPException(status_code=502, detail="Failed to get a response from the language model.")

    # Step 3: success
    logger.info(
        "Chat OK id=%s time=%s user=%s",
        result.conversation_id,
        result.response_time,
        principal.user_id,
    )
    return result


# Cell 3b: Phase 9 Unit 5 — resume paused HITL approval (same ownership as chat thread)
@router.post("/approvals/decision", response_model=ApprovalDecisionResponse)
async def approval_decision(
    request: ApprovalDecisionRequest,
    authorization: str | None = Header(default=None),
    x_correlation_id: str | None = Header(default=None),
):
    principal = require_user_or_admin(authorization, x_correlation_id)
    try:
        result = await run_approval_decision(
            request,
            principal=principal,
            authorization=authorization,
        )
    except CheckpointOwnershipError as error:
        logger.warning(
            "Approval forbidden | category=%s correlation=%s route=%s",
            classify_ai_error(error),
            principal.correlation_id,
            current_chat_route(),
        )
        raise HTTPException(status_code=403, detail=str(error)) from error
    except PermissionError as error:
        logger.warning(
            "Approval forbidden | category=%s correlation=%s route=%s",
            classify_ai_error(error),
            principal.correlation_id,
            current_chat_route(),
        )
        raise HTTPException(status_code=403, detail=str(error)) from error
    except ValueError as error:
        logger.warning(
            "Approval rejected | category=%s correlation=%s route=%s",
            classify_ai_error(error),
            principal.correlation_id,
            current_chat_route(),
        )
        raise HTTPException(status_code=400, detail=str(error)) from error
    except OllamaBusyError as error:
        logger.warning(
            "Ollama busy during approval | category=%s correlation=%s route=%s",
            classify_ai_error(error),
            principal.correlation_id,
            current_chat_route(),
        )
        raise HTTPException(
            status_code=503,
            detail="The AI model is busy. Please try again in a moment.",
        )

    logger.info(
        "Approval decision OK id=%s approved=%s user=%s",
        result.approval_id,
        result.approved,
        principal.user_id,
    )
    return result


# Cell 4: optional LangSmith thumbs feedback
@router.post("/feedback", response_model=FeedbackResponse)
async def feedback(
    request: FeedbackRequest,
    authorization: str | None = Header(default=None),
    x_correlation_id: str | None = Header(default=None),
):
    principal = require_user_or_admin(authorization, x_correlation_id)

    # Step 1: map thumbs to a 0..1 score and try upload (helper never raises for LangSmith issues)
    score = score_from_rating(request.rating)
    comment = (request.comment or "").strip()
    outcome = submit_run_feedback(
        request.run_id,
        score,
        comment=comment,
        key="user_thumb",
        user_id=principal.user_id,
    )

    # Step 2: success
    if outcome.get("accepted"):
        logger.info("Feedback accepted | rating=%s user=%s", request.rating, principal.user_id)
        return FeedbackResponse(accepted=True, key="user_thumb")

    # Step 3: tracing off / upload skipped — HTTP 200 so Angular can show a soft message.
    # Run ownership is authorized by ASP.NET before this route is reached.
    reason = outcome.get("reason") or "upload_failed"
    logger.info(
        "Feedback not accepted | rating=%s user=%s reason=%s",
        request.rating,
        principal.user_id,
        reason,
    )
    detail_by_reason = {
        "tracing_off": "Feedback was not recorded (tracing off, missing key, or LangSmith unreachable).",
        "missing_user": "Feedback was not recorded (authenticated user is required).",
        "missing_run": "Feedback was not recorded (run id is required).",
        "upload_failed": "Feedback was not recorded (LangSmith upload failed).",
    }
    return FeedbackResponse(
        accepted=False,
        key="user_thumb",
        detail=detail_by_reason.get(
            reason,
            "Feedback was not recorded (tracing off, missing key, or LangSmith unreachable).",
        ),
    )


# Cell 5: models endpoint
@router.get("/models", response_model=ModelsResponse)
async def list_models(
    authorization: str | None = Header(default=None),
    x_correlation_id: str | None = Header(default=None),
):
    principal = require_user_or_admin(authorization, x_correlation_id)

    # Step 1: ask Ollama for installed models
    try:
        models = await get_installed_models()
    # Step 2: turn known problems into clear HTTP errors
    except OllamaConnectionError as error:
        logger.error(
            "Ollama unavailable while listing models | category=%s correlation=%s route=-",
            classify_ai_error(error),
            principal.correlation_id,
        )
        raise HTTPException(status_code=503, detail="Ollama is unavailable. Ensure it is running locally.")
    except OllamaServiceError as error:
        logger.error(
            "Failed to list Ollama models | category=%s correlation=%s route=-",
            classify_ai_error(error),
            principal.correlation_id,
        )
        raise HTTPException(status_code=502, detail="Failed to list models from Ollama.")

    # Step 3: success
    return ModelsResponse(models=models, configured_model=config.OLLAMA_MODEL)
