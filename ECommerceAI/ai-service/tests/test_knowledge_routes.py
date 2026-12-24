"""
Tests for app/api/knowledge_routes.py (RAG Phase E + internal JWT)

Cases:
  - missing internal token -> 401
  - non-admin token on ingest -> 403
  - admin token allows ingest/delete/status/documents
  - ask requires user/admin token
  - ask error mapping preserved
No Ollama and no ChromaDB are used: the services are replaced with fakes (monkeypatch).
"""

from unittest.mock import AsyncMock

from app.services.exceptions import (
    KnowledgeDirectoryError,
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaServiceError,
    OllamaTimeoutError,
    VectorIndexOutdatedError,
    VectorStoreError,
)
from tests.auth_helpers import mint_internal_token


# Cell 1: helpers


def fake_source():
    return {
        "source": "shipping-faq.md",
        "source_path": "faq/shipping-faq.md",
        "document_type": "faq",
        "chunk_index": 1,
        "score": 0.737,
        "excerpt": "Express shipping takes 1 to 2 business days.",
    }


def fake_report():
    return {
        "added": ["faq/shipping-faq.md"],
        "updated": [],
        "unchanged": ["faq/account-faq.md"],
        "errors": [{"source_path": "faq/bad.bin", "reason": "File is not valid UTF-8 text"}],
        "duplicates": [{"source_path": "faq/copy.md", "same_as": "faq/account-faq.md"}],
        "stale": [],
    }


# Cell 2: auth rules


def test_ingest_without_token_is_401(anonymous_client):
    response = anonymous_client.post("/api/knowledge/ingest")
    assert response.status_code == 401


def test_ingest_with_user_token_is_403(client, monkeypatch):
    monkeypatch.setattr("app.api.knowledge_routes.ingest_faq_documents", AsyncMock(return_value=fake_report()))
    response = client.post("/api/knowledge/ingest")
    assert response.status_code == 403


def test_ingest_with_bad_signature_is_401(anonymous_client):
    token = mint_internal_token(
        subject="22222222-2222-2222-2222-222222222222",
        roles=["Admin"],
        key="wrong-key-that-is-long-enough-32chars!!",
    )
    response = anonymous_client.post(
        "/api/knowledge/ingest",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 401


def test_delete_without_token_is_401(anonymous_client):
    response = anonymous_client.delete(
        "/api/knowledge/documents",
        params={"source_path": "faq/shipping-faq.md"},
    )
    assert response.status_code == 401


def test_ingest_with_x_admin_key_only_is_401(anonymous_client, monkeypatch):
    # Hardening Phase 1: X-Admin-Key alone must never authorize mutations.
    monkeypatch.setattr("app.api.knowledge_routes.ingest_faq_documents", AsyncMock(return_value=fake_report()))
    response = anonymous_client.post(
        "/api/knowledge/ingest",
        headers={"X-Admin-Key": "any-value-must-be-ignored"},
    )
    assert response.status_code == 401


def test_status_with_x_admin_key_only_is_401(anonymous_client, monkeypatch):
    monkeypatch.setattr(
        "app.api.knowledge_routes.check_vector_store_health",
        lambda: {"chroma_status": "ok", "collection": "ecommerce_faq", "document_count": 0, "chunk_count": 0},
    )
    monkeypatch.setattr("app.api.knowledge_routes.check_embedding_model", AsyncMock(return_value="ready"))
    response = anonymous_client.get(
        "/api/knowledge/status",
        headers={"X-Admin-Key": "any-value-must-be-ignored"},
    )
    assert response.status_code == 401


# Cell 3: ingest (admin)


def test_ingest_with_admin_returns_the_report(admin_client, monkeypatch):
    monkeypatch.setattr("app.api.knowledge_routes.ingest_faq_documents", AsyncMock(return_value=fake_report()))
    response = admin_client.post("/api/knowledge/ingest")
    assert response.status_code == 200
    body = response.json()
    assert body["added"] == ["faq/shipping-faq.md"]
    assert body["errors"] == [{"source_path": "faq/bad.bin", "reason": "File is not valid UTF-8 text"}]
    assert body["duplicates"] == [{"source_path": "faq/copy.md", "same_as": "faq/account-faq.md"}]


def test_ingest_with_missing_faq_folder_is_500_with_safe_message(admin_client, monkeypatch):
    monkeypatch.setattr(
        "app.api.knowledge_routes.ingest_faq_documents",
        AsyncMock(side_effect=KnowledgeDirectoryError("FAQ folder not found: C:/secret/path")),
    )
    response = admin_client.post("/api/knowledge/ingest")
    assert response.status_code == 500
    assert response.json()["detail"] == "The FAQ folder was not found on the server."
    assert "secret" not in response.text


# Cell 4: delete (admin)


def test_delete_with_admin_removes_chunks(admin_client, monkeypatch):
    monkeypatch.setattr("app.api.knowledge_routes.delete_document", lambda source_path: 3)
    response = admin_client.delete(
        "/api/knowledge/documents",
        params={"source_path": "faq/shipping-faq.md"},
    )
    assert response.status_code == 200
    assert response.json() == {"source_path": "faq/shipping-faq.md", "chunks_deleted": 3}


def test_delete_unknown_path_is_404(admin_client, monkeypatch):
    monkeypatch.setattr("app.api.knowledge_routes.delete_document", lambda source_path: 0)
    response = admin_client.delete(
        "/api/knowledge/documents",
        params={"source_path": "faq/nope.md"},
    )
    assert response.status_code == 404


def test_delete_without_source_path_is_422(admin_client):
    response = admin_client.delete("/api/knowledge/documents")
    assert response.status_code == 422


# Cell 5: status and document list (Admin)


def test_documents_list_requires_admin_and_hides_the_hash(admin_client, monkeypatch):
    monkeypatch.setattr(
        "app.api.knowledge_routes.summarize_stored_documents",
        lambda: [
            {
                "source": "shipping-faq.md",
                "source_path": "faq/shipping-faq.md",
                "document_type": "faq",
                "ingested_at": "2026-12-03T12:00:00+00:00",
                "content_hash": "abc",
                "chunk_count": 2,
            }
        ],
    )
    response = admin_client.get("/api/knowledge/documents")
    assert response.status_code == 200
    document = response.json()["documents"][0]
    assert document["source_path"] == "faq/shipping-faq.md"
    assert document["chunk_count"] == 2
    assert "content_hash" not in document


def test_documents_list_rejects_user(client):
    response = client.get("/api/knowledge/documents")
    assert response.status_code == 403


def test_status_reports_ready(admin_client, monkeypatch):
    monkeypatch.setattr(
        "app.api.knowledge_routes.check_vector_store_health",
        lambda: {"chroma_status": "ok", "collection": "ecommerce_faq", "document_count": 6, "chunk_count": 7},
    )
    monkeypatch.setattr("app.api.knowledge_routes.check_embedding_model", AsyncMock(return_value="ready"))
    response = admin_client.get("/api/knowledge/status")
    assert response.status_code == 200
    assert response.json() == {
        "chroma_status": "ok",
        "collection": "ecommerce_faq",
        "document_count": 6,
        "chunk_count": 7,
        "embedding_status": "ready",
    }


def test_status_reports_needs_reindex(admin_client, monkeypatch):
    monkeypatch.setattr(
        "app.api.knowledge_routes.check_vector_store_health",
        lambda: {"chroma_status": "needs_reindex", "collection": "ecommerce_faq", "document_count": 0, "chunk_count": 0},
    )
    monkeypatch.setattr("app.api.knowledge_routes.check_embedding_model", AsyncMock(return_value="model_missing"))
    response = admin_client.get("/api/knowledge/status")
    assert response.status_code == 200
    assert response.json()["chroma_status"] == "needs_reindex"
    assert response.json()["embedding_status"] == "model_missing"


# Cell 6: ask (User/Admin)


def test_ask_returns_answer_and_sources(client, monkeypatch):
    monkeypatch.setattr(
        "app.api.knowledge_routes.answer_question",
        AsyncMock(return_value={"answer": "Express shipping takes 1 to 2 business days.", "found": True, "sources": [fake_source()]}),
    )
    response = client.post("/api/knowledge/ask", json={"question": "How long is express shipping?"})
    assert response.status_code == 200
    body = response.json()
    assert body["found"] is True
    assert body["answer"] == "Express shipping takes 1 to 2 business days."
    assert body["sources"][0]["source_path"] == "faq/shipping-faq.md"


def test_ask_not_found_returns_no_sources(client, monkeypatch):
    monkeypatch.setattr(
        "app.api.knowledge_routes.answer_question",
        AsyncMock(return_value={"answer": "I could not find this.", "found": False, "sources": []}),
    )
    response = client.post("/api/knowledge/ask", json={"question": "Do you sell shoes?"})
    assert response.status_code == 200
    assert response.json() == {"answer": "I could not find this.", "found": False, "sources": []}


def test_ask_without_token_is_401(anonymous_client):
    response = anonymous_client.post("/api/knowledge/ask", json={"question": "How long?"})
    assert response.status_code == 401


def test_ask_spaces_only_is_422(client):
    response = client.post("/api/knowledge/ask", json={"question": "    "})
    assert response.status_code == 422


def test_ask_question_too_long_is_422(client):
    response = client.post("/api/knowledge/ask", json={"question": "a" * 501})
    assert response.status_code == 422


def _ask_with_error(client, monkeypatch, error):
    monkeypatch.setattr("app.api.knowledge_routes.answer_question", AsyncMock(side_effect=error))
    return client.post("/api/knowledge/ask", json={"question": "How long?"})


def test_ask_ollama_down_is_503(client, monkeypatch):
    response = _ask_with_error(client, monkeypatch, OllamaConnectionError("refused"))
    assert response.status_code == 503


def test_ask_ollama_too_slow_is_503(client, monkeypatch):
    response = _ask_with_error(client, monkeypatch, OllamaTimeoutError("slow"))
    assert response.status_code == 503
    assert "too long" in response.json()["detail"]


def test_ask_model_not_installed_is_404(client, monkeypatch):
    response = _ask_with_error(client, monkeypatch, OllamaModelNotFoundError("missing"))
    assert response.status_code == 404


def test_ask_other_ollama_error_is_502(client, monkeypatch):
    response = _ask_with_error(client, monkeypatch, OllamaServiceError("boom"))
    assert response.status_code == 502


def test_ask_outdated_index_is_409(client, monkeypatch):
    response = _ask_with_error(client, monkeypatch, VectorIndexOutdatedError("old l2 index"))
    assert response.status_code == 409


def test_ask_chroma_unavailable_is_503(client, monkeypatch):
    response = _ask_with_error(client, monkeypatch, VectorStoreError("cannot open"))
    assert response.status_code == 503
    assert response.json()["detail"] == "The knowledge base is unavailable."
