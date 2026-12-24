"""
Tests for app/services/vector_store.py (RAG Phase B)

These tests use a REAL ChromaDB, stored in a temporary folder.
The embedding model is replaced by LangChain's FakeEmbeddings (no Ollama).
"""

import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings

from app.services.embedding_service import create_embedding_model
from app.services.exceptions import VectorIndexOutdatedError, VectorStoreError
from app.services.vector_store import (
    check_vector_store_health,
    delete_chunks,
    get_stored_chunk_ids,
    open_vector_store,
    save_chunks,
    search_chunks_by_vector,
    summarize_stored_documents,
)


def use_test_store(monkeypatch, folder):
    # Point ChromaDB at a temporary folder and use a fake 3-number embedding model
    monkeypatch.setattr("app.services.vector_store.config.CHROMA_DIR", folder)
    monkeypatch.setattr("app.services.vector_store.config.CHROMA_COLLECTION_NAME", "test_faq")
    monkeypatch.setattr("app.services.vector_store.create_embedding_model", lambda: FakeEmbeddings(size=3))


def make_chunk(text, source_path, chunk_index=0):
    return Document(
        page_content=text,
        metadata={
            "source": source_path.split("/")[-1],
            "source_path": source_path,
            "document_type": "faq",
            "ingested_at": "2026-01-01T00:00:00+00:00",
            "content_hash": "hash-" + source_path,
            "chunk_index": chunk_index,
        },
    )


# Cell 1: saving and reading back


async def test_saved_chunk_can_be_read_back_with_its_metadata(tmp_path, monkeypatch):
    # Step 1: fake data — one chunk from shipping-faq.md
    use_test_store(monkeypatch, tmp_path / "chroma")
    chunk = make_chunk("Standard shipping takes 3 to 5 business days.", "faq/shipping-faq.md")

    # Step 2: save it with id "c1", then read the stored ids and the summary
    await save_chunks([chunk], ["c1"])
    ids = get_stored_chunk_ids("faq/shipping-faq.md")
    summary = summarize_stored_documents()

    # Step 3: the id is stored, and the summary keeps the source metadata
    # Example output: [{"source": "shipping-faq.md", "source_path": "faq/shipping-faq.md", "chunk_count": 1, ...}]
    assert ids == ["c1"]
    assert summary[0]["source"] == "shipping-faq.md"
    assert summary[0]["source_path"] == "faq/shipping-faq.md"
    assert summary[0]["document_type"] == "faq"
    assert summary[0]["chunk_count"] == 1


async def test_chroma_writes_its_database_file_to_the_folder(tmp_path, monkeypatch):
    # Step 1: a folder that does not exist yet
    folder = tmp_path / "chroma"
    use_test_store(monkeypatch, folder)

    # Step 2: save one chunk
    await save_chunks([make_chunk("Returns within 30 days.", "faq/returns.md")], ["r1"])

    # Step 3: the folder was created and ChromaDB wrote its sqlite file there (persistent storage)
    assert folder.is_dir()
    assert (folder / "chroma.sqlite3").is_file()


async def test_saving_the_same_id_twice_does_not_duplicate(tmp_path, monkeypatch):
    # Step 1: fake data — the same chunk with the same id
    use_test_store(monkeypatch, tmp_path / "chroma")
    chunk = make_chunk("Orders after 15:00 ship the next day.", "faq/shipping-faq.md")

    # Step 2: save it twice
    await save_chunks([chunk], ["same-id"])
    await save_chunks([chunk], ["same-id"])

    # Step 3: still one stored chunk
    assert get_stored_chunk_ids("faq/shipping-faq.md") == ["same-id"]


# Cell 2: deleting


async def test_delete_chunks_removes_only_those_ids(tmp_path, monkeypatch):
    # Step 1: two chunks from two files
    use_test_store(monkeypatch, tmp_path / "chroma")
    await save_chunks(
        [make_chunk("Shipping text.", "faq/shipping-faq.md"), make_chunk("Returns text.", "faq/returns.md")],
        ["s1", "r1"],
    )

    # Step 2: delete only the shipping chunk
    delete_chunks(["s1"])

    # Step 3: returns is still stored; shipping is gone
    assert get_stored_chunk_ids("faq/shipping-faq.md") == []
    assert get_stored_chunk_ids("faq/returns.md") == ["r1"]


# Cell 3: health and failures


async def test_health_reports_ok_with_counts(tmp_path, monkeypatch):
    # Step 1: two chunks from one file
    use_test_store(monkeypatch, tmp_path / "chroma")
    await save_chunks([make_chunk("Part one.", "faq/a.md", 0), make_chunk("Part two.", "faq/a.md", 1)], ["a0", "a1"])

    # Step 2: health check
    health = check_vector_store_health()

    # Step 3: ok, one document, two chunks. No folder path is returned.
    # Example output: {"chroma_status": "ok", "collection": "test_faq", "document_count": 1, "chunk_count": 2}
    assert health["chroma_status"] == "ok"
    assert health["document_count"] == 1
    assert health["chunk_count"] == 2
    assert "path" not in str(health).lower()


def test_chromadb_unavailable_raises_vector_store_error(tmp_path, monkeypatch):
    # Step 1: make ChromaDB fail when it tries to open
    use_test_store(monkeypatch, tmp_path / "chroma")

    def broken_chroma(**kwargs):
        raise RuntimeError("database file is locked")

    monkeypatch.setattr("app.services.vector_store.Chroma", broken_chroma)

    # Step 2: try to open the store
    # Step 3: a clear VectorStoreError, not a raw library error
    with pytest.raises(VectorStoreError) as error_info:
        open_vector_store()
    assert "unavailable" in str(error_info.value)


def test_health_reports_needs_reindex_for_an_old_l2_index(tmp_path, monkeypatch):
    # Step 1: a collection built with the old l2 distance (Phase B), in the test folder
    use_test_store(monkeypatch, tmp_path / "chroma")
    Chroma(
        collection_name="test_faq",
        embedding_function=FakeEmbeddings(size=3),
        persist_directory=str(tmp_path / "chroma"),
        collection_configuration={"hnsw": {"space": "l2"}},
    )

    # Step 2: health check
    health = check_vector_store_health()

    # Step 3: the health check says the index must be rebuilt, not that the database is broken
    assert health["chroma_status"] == "needs_reindex"


def test_health_check_reports_unavailable_instead_of_crashing(tmp_path, monkeypatch):
    # Step 1: ChromaDB cannot open
    use_test_store(monkeypatch, tmp_path / "chroma")

    def broken_chroma(**kwargs):
        raise RuntimeError("database file is locked")

    monkeypatch.setattr("app.services.vector_store.Chroma", broken_chroma)

    # Step 2: health check
    health = check_vector_store_health()

    # Step 3: reported as unavailable with zero counts
    assert health["chroma_status"] == "unavailable"
    assert health["chunk_count"] == 0


# Cell 4: embedding model identity


def test_embedding_function_uses_the_embedding_role_not_the_chat_model(monkeypatch):
    monkeypatch.setattr("app.services.embedding_service.config.EMBEDDING_MODEL", "nomic-embed-text")
    monkeypatch.setattr("app.services.embedding_service.config.OLLAMA_MODEL", "llama3.2:3b")

    model = create_embedding_model()

    assert model.model == "nomic-embed-text"
    assert model.model != "llama3.2:3b"


async def test_new_chunks_record_the_embedding_model_and_width(tmp_path, monkeypatch):
    use_test_store(monkeypatch, tmp_path / "chroma")
    monkeypatch.setattr("app.services.vector_store.config.EMBEDDING_MODEL", "nomic-embed-text")
    monkeypatch.setattr("app.services.vector_store.config.OLLAMA_MODEL", "llama3.2:3b")

    await save_chunks([make_chunk("Standard shipping takes 3 to 5 business days.", "faq/shipping-faq.md")], ["c1"])

    metadata = open_vector_store()._collection.metadata
    assert metadata["embedding_model"] == "nomic-embed-text"
    assert metadata["embedding_model"] != "llama3.2:3b"
    assert metadata["embedding_dimensions"] == 3


async def test_unstamped_collection_can_still_be_searched(tmp_path, monkeypatch):
    folder = tmp_path / "chroma"
    use_test_store(monkeypatch, folder)
    Chroma(
        collection_name="test_faq",
        embedding_function=FakeEmbeddings(size=3),
        persist_directory=str(folder),
        collection_configuration={"hnsw": {"space": "cosine"}},
    ).add_texts(
        ["Standard shipping takes 3 to 5 business days."],
        ids=["legacy"],
        metadatas=[make_chunk("Standard shipping takes 3 to 5 business days.", "faq/shipping-faq.md").metadata],
    )

    hits = await search_chunks_by_vector([0.1, 0.2, 0.3], 1)

    metadata = open_vector_store()._collection.metadata or {}
    assert not str(metadata.get("embedding_model") or "").strip()
    assert hits[0][0].metadata["source_path"] == "faq/shipping-faq.md"


async def test_mismatched_embedding_model_refuses_search(tmp_path, monkeypatch):
    use_test_store(monkeypatch, tmp_path / "chroma")
    monkeypatch.setattr("app.services.vector_store.config.EMBEDDING_MODEL", "nomic-embed-text")
    await save_chunks([make_chunk("Standard shipping takes 3 to 5 business days.", "faq/shipping-faq.md")], ["c1"])
    monkeypatch.setattr("app.services.vector_store.config.EMBEDDING_MODEL", "some-other-model")

    with pytest.raises(VectorIndexOutdatedError, match="some-other-model"):
        open_vector_store()
    with pytest.raises(VectorIndexOutdatedError, match="some-other-model"):
        await search_chunks_by_vector([0.1, 0.2, 0.3], 1)
