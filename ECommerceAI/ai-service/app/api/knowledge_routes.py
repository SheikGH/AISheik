"""
Knowledge base endpoints (RAG Phase E). They live apart from the chat routes.

  GET    /api/knowledge/status      -> is the knowledge base ready?          (Admin)
  GET    /api/knowledge/documents   -> which FAQ files are stored?           (Admin)
  POST   /api/knowledge/ask         -> answer a question from the FAQ        (User/Admin)
  POST   /api/knowledge/ingest      -> load and update the FAQ files         (Admin)
  DELETE /api/knowledge/documents   -> remove one file's stored chunks       (Admin)

All routes require the internal JWT from ASP.NET Core.
Admin mutations require the Admin role inside that token.
"""

# Cell 1: imports and setup
import asyncio
import logging

from fastapi import APIRouter, Header, HTTPException, Query

from app.auth.internal_jwt import require_admin, require_user_or_admin
from app.models.schemas import (
    AskRequest,
    AskResponse,
    DeleteDocumentResponse,
    IngestReportResponse,
    KnowledgeDocument,
    KnowledgeDocumentsResponse,
    KnowledgeSource,
    KnowledgeStatusResponse,
)
from app.services.embedding_service import check_embedding_model
from app.services.exceptions import (
    KnowledgeDirectoryError,
    KnowledgeError,
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaServiceError,
    OllamaTimeoutError,
    VectorIndexOutdatedError,
    VectorStoreError,
    classify_ai_error,
)
from app.services.knowledge_ingestion import delete_document, ingest_faq_documents
from app.services.rag_chain import answer_question
from app.services.vector_store import check_vector_store_health, summarize_stored_documents

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


# Cell 2: turn our error types into HTTP errors (no stack traces, no internal details)
def to_http_error(error: Exception, *, correlation_id: str | None = None) -> HTTPException:
    # The category is internal. The HTTP sentence below is unchanged.
    logger.warning(
        "Knowledge request failed | category=%s correlation=%s route=-",
        classify_ai_error(error),
        (correlation_id or "").strip() or "-",
    )
    # Order matters: more specific error types come first
    if isinstance(error, OllamaModelNotFoundError):
        return HTTPException(status_code=404, detail="A model is not installed in Ollama.")

    if isinstance(error, OllamaTimeoutError):
        return HTTPException(status_code=503, detail="Ollama took too long to answer. Please try again in a moment.")
    if isinstance(error, OllamaConnectionError):
        return HTTPException(status_code=503, detail="Ollama is unavailable. Ensure it is running locally.")

    if isinstance(error, VectorIndexOutdatedError):
        return HTTPException(
            status_code=409,
            detail="The knowledge index is outdated. Please re-ingest the FAQ files.",
        )

    if isinstance(error, KnowledgeDirectoryError):
        return HTTPException(status_code=500, detail="The FAQ folder was not found on the server.")

    if isinstance(error, VectorStoreError):
        return HTTPException(status_code=503, detail="The knowledge base is unavailable.")

    if isinstance(error, OllamaServiceError):
        return HTTPException(status_code=502, detail="Failed to get a response from the language model.")

    if isinstance(error, KnowledgeError):
        return HTTPException(status_code=502, detail="Knowledge service failed.")

    if isinstance(error, ValueError):
        return HTTPException(status_code=400, detail=str(error))

    return HTTPException(status_code=500, detail="An unexpected error occurred.")


# Cell 3: knowledge base status (Admin)
@router.get("/status", response_model=KnowledgeStatusResponse)
async def knowledge_status(
    authorization: str | None = Header(default=None),
    x_correlation_id: str | None = Header(default=None),
):
    require_admin(authorization, x_correlation_id)

    store_report = await asyncio.to_thread(check_vector_store_health)
    embedding_status = await check_embedding_model()
    return KnowledgeStatusResponse(**store_report, embedding_status=embedding_status)


# Cell 4: list the stored FAQ files (Admin)
@router.get("/documents", response_model=KnowledgeDocumentsResponse)
async def list_documents(
    authorization: str | None = Header(default=None),
    x_correlation_id: str | None = Header(default=None),
):
    require_admin(authorization, x_correlation_id)

    try:
        items = await asyncio.to_thread(summarize_stored_documents)
    except VectorStoreError as error:
        raise to_http_error(error, correlation_id=x_correlation_id) from error

    return KnowledgeDocumentsResponse(documents=[KnowledgeDocument(**item) for item in items])


# Cell 5: answer a customer question from the FAQ (User/Admin)
@router.post("/ask", response_model=AskResponse)
async def ask(
    request: AskRequest,
    authorization: str | None = Header(default=None),
    x_correlation_id: str | None = Header(default=None),
):
    principal = require_user_or_admin(authorization, x_correlation_id)

    try:
        result = await answer_question(request.question)
    except (ValueError, OllamaServiceError, VectorStoreError) as error:
        raise to_http_error(error, correlation_id=principal.correlation_id) from error

    logger.info(
        "Knowledge answer found=%s sources=%s user=%s",
        result["found"],
        len(result["sources"]),
        principal.user_id,
    )

    sources = [KnowledgeSource(**source) for source in result["sources"]]
    return AskResponse(answer=result["answer"], found=result["found"], sources=sources)


# Cell 6: load and update the FAQ files (Admin)
@router.post("/ingest", response_model=IngestReportResponse)
async def ingest(
    authorization: str | None = Header(default=None),
    x_correlation_id: str | None = Header(default=None),
):
    require_admin(authorization, x_correlation_id)

    try:
        report = await ingest_faq_documents()
    except (KnowledgeError, OllamaServiceError, VectorStoreError) as error:
        raise to_http_error(error, correlation_id=x_correlation_id) from error

    logger.info(
        "Ingest by admin: added=%s updated=%s unchanged=%s errors=%s",
        len(report["added"]),
        len(report["updated"]),
        len(report["unchanged"]),
        len(report["errors"]),
    )
    return IngestReportResponse(**report)


# Cell 7: remove one file's chunks from ChromaDB (Admin)
@router.delete("/documents", response_model=DeleteDocumentResponse)
async def remove_document(
    source_path: str = Query(..., min_length=1, max_length=200),
    authorization: str | None = Header(default=None),
    x_correlation_id: str | None = Header(default=None),
):
    require_admin(authorization, x_correlation_id)

    try:
        removed = await asyncio.to_thread(delete_document, source_path)
    except (KnowledgeError, VectorStoreError) as error:
        raise to_http_error(error, correlation_id=x_correlation_id) from error

    if removed == 0:
        raise HTTPException(status_code=404, detail="No stored chunks for that source_path.")

    logger.info("Delete by admin: source_path=%s chunks=%s", source_path, removed)
    return DeleteDocumentResponse(source_path=source_path, chunks_deleted=removed)
