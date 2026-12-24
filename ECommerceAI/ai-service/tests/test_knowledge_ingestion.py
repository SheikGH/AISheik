"""
Tests for app/services/knowledge_ingestion.py (RAG Phase B)

Covers: first load, duplicate runs, updates, deletion, duplicate text,
Ollama down, ChromaDB down, missing folder, and controlled reindex.

ChromaDB is REAL and stored in a temporary folder.
The embedding model is LangChain's FakeEmbeddings. Each test records how
many texts were sent for embedding, so we can prove unchanged files are skipped.
"""

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import FakeEmbeddings

from app.services.embedding_service import create_embedding_model as real_create_embedding_model
from app.services.exceptions import (
    KnowledgeDirectoryError,
    KnowledgeError,
    OllamaConnectionError,
    VectorStoreError,
)
from app.services.knowledge_ingestion import (
    delete_document,
    ingest_faq_documents,
    make_chunk_id,
    reindex_knowledge_base,
)
from app.services.vector_store import open_vector_store, save_chunks, summarize_stored_documents


# Cell 1: test setup helpers


def use_test_setup(monkeypatch, root):
    # Step 1: FAQ files live under root/ai-resources/faq, Chroma under root/chroma
    knowledge = root / "ai-resources"
    monkeypatch.setattr("app.services.document_loader.config.KNOWLEDGE_DIR", knowledge)
    monkeypatch.setattr("app.services.vector_store.config.CHROMA_DIR", root / "chroma")
    monkeypatch.setattr("app.services.vector_store.config.CHROMA_COLLECTION_NAME", "test_faq")

    # Step 2: fake 3-number embeddings and the standard chunk sizes
    monkeypatch.setattr("app.services.vector_store.create_embedding_model", lambda: FakeEmbeddings(size=3))
    monkeypatch.setattr("app.services.text_chunker.config.CHUNK_SIZE", 500)
    monkeypatch.setattr("app.services.text_chunker.config.CHUNK_OVERLAP", 100)
    return knowledge


def record_embedding_calls(monkeypatch):
    # Each call to embed_documents appends the list of texts it was asked to embed
    calls = []

    def fake_embed_documents(self, texts):
        calls.append(list(texts))
        return [[float(len(text)), 1.0, 0.5] for text in texts]

    monkeypatch.setattr(FakeEmbeddings, "embed_documents", fake_embed_documents)
    return calls


def write_faq(knowledge, name, text):
    faq = knowledge / "faq"
    faq.mkdir(parents=True, exist_ok=True)
    (faq / name).write_text(text, encoding="utf-8")


def stored_texts(source_path):
    # Read the stored chunk text for one file straight from ChromaDB
    store = open_vector_store()
    return store.get(where={"source_path": source_path}, include=["documents"])["documents"]


def stored_counts():
    # Map each stored source_path to its chunk count
    return {item["source_path"]: item["chunk_count"] for item in summarize_stored_documents()}


# Cell 2: first run and repeated runs


async def test_first_run_adds_each_file_and_embeds_the_new_chunks(tmp_path, monkeypatch):
    # Step 1: two small FAQ files and a recording embedding model
    knowledge = use_test_setup(monkeypatch, tmp_path)
    write_faq(knowledge, "shipping-faq.md", "Standard shipping takes 3 to 5 business days.")
    write_faq(knowledge, "returns.txt", "Returns are accepted within 30 days.")
    calls = record_embedding_calls(monkeypatch)

    # Step 2: ingest
    report = await ingest_faq_documents()

    # Step 3: both files were added. Each file is embedded in its own call, so a failure
    # in one file cannot leave another file half-saved.
    # Example output: {"added": ["faq/returns.txt", "faq/shipping-faq.md"], "unchanged": [], ...}
    assert report["added"] == ["faq/returns.txt", "faq/shipping-faq.md"]
    assert report["updated"] == []
    assert len(calls) == 2
    assert sorted(text for call in calls for text in call) == sorted(
        ["Returns are accepted within 30 days.", "Standard shipping takes 3 to 5 business days."]
    )
    assert stored_counts() == {"faq/returns.txt": 1, "faq/shipping-faq.md": 1}


async def test_running_twice_creates_no_duplicates_and_embeds_nothing_new(tmp_path, monkeypatch):
    # Step 1: ingest once
    knowledge = use_test_setup(monkeypatch, tmp_path)
    write_faq(knowledge, "shipping-faq.md", "Standard shipping takes 3 to 5 business days.")
    calls = record_embedding_calls(monkeypatch)
    await ingest_faq_documents()

    # Step 2: ingest again with no file changes
    report = await ingest_faq_documents()

    # Step 3: the file is unchanged, no new embedding call, and still one chunk
    assert report["unchanged"] == ["faq/shipping-faq.md"]
    assert report["added"] == []
    assert len(calls) == 1
    assert stored_counts() == {"faq/shipping-faq.md": 1}


# Cell 3: updates and stale chunks


async def test_changed_file_is_updated_and_old_text_is_replaced(tmp_path, monkeypatch):
    # Step 1: two files ingested
    knowledge = use_test_setup(monkeypatch, tmp_path)
    write_faq(knowledge, "shipping-faq.md", "Standard shipping takes 3 to 5 business days.")
    write_faq(knowledge, "returns.txt", "Returns are accepted within 30 days.")
    calls = record_embedding_calls(monkeypatch)
    await ingest_faq_documents()

    # Step 2: change only returns.txt, then ingest again
    write_faq(knowledge, "returns.txt", "Returns are accepted within 14 days.")
    calls.clear()
    report = await ingest_faq_documents()

    # Step 3: returns is updated, shipping is unchanged (not re-embedded), old text is gone
    assert report["updated"] == ["faq/returns.txt"]
    assert report["unchanged"] == ["faq/shipping-faq.md"]
    assert calls == [["Returns are accepted within 14 days."]]
    assert stored_texts("faq/returns.txt") == ["Returns are accepted within 14 days."]


async def test_shorter_edit_removes_the_extra_old_chunks(tmp_path, monkeypatch):
    # Step 1: a long file (1,200 characters) becomes several chunks
    knowledge = use_test_setup(monkeypatch, tmp_path)
    write_faq(knowledge, "shipping-faq.md", "a" * 1200)
    record_embedding_calls(monkeypatch)
    await ingest_faq_documents()
    assert stored_counts()["faq/shipping-faq.md"] > 1

    # Step 2: the file is cut down to a short paragraph
    write_faq(knowledge, "shipping-faq.md", "b" * 200)
    await ingest_faq_documents()

    # Step 3: only the new single chunk is left, so the old pieces were removed
    assert stored_counts() == {"faq/shipping-faq.md": 1}
    assert stored_texts("faq/shipping-faq.md") == ["b" * 200]


# Cell 4: deletion and stale files


async def test_removed_file_is_reported_stale_then_deleted_on_purpose(tmp_path, monkeypatch):
    # Step 1: two files ingested
    knowledge = use_test_setup(monkeypatch, tmp_path)
    write_faq(knowledge, "shipping-faq.md", "Standard shipping takes 3 to 5 business days.")
    write_faq(knowledge, "returns.txt", "Returns are accepted within 30 days.")
    record_embedding_calls(monkeypatch)
    await ingest_faq_documents()

    # Step 2: remove returns.txt from disk and ingest again
    (knowledge / "faq" / "returns.txt").unlink()
    report = await ingest_faq_documents()

    # Step 3: it is reported as stale but NOT deleted automatically
    assert report["stale"] == ["faq/returns.txt"]
    assert "faq/returns.txt" in stored_counts()

    # Step 4: delete it on purpose, then check an unknown path
    removed = delete_document("faq/returns.txt")
    unknown = delete_document("faq/never-existed.md")

    # Step 5: the chunk is gone; unknown paths remove nothing
    assert removed == 1
    assert unknown == 0
    assert stored_counts() == {"faq/shipping-faq.md": 1}


async def test_identical_text_under_two_names_is_stored_once(tmp_path, monkeypatch):
    # Step 1: two files with the same text
    knowledge = use_test_setup(monkeypatch, tmp_path)
    write_faq(knowledge, "a.md", "Same policy text.")
    write_faq(knowledge, "b.md", "Same policy text.")
    record_embedding_calls(monkeypatch)

    # Step 2: ingest
    report = await ingest_faq_documents()

    # Step 3: a.md is stored; b.md is reported as a duplicate of a.md
    assert report["added"] == ["faq/a.md"]
    assert report["duplicates"] == [{"source_path": "faq/b.md", "same_as": "faq/a.md"}]
    assert stored_counts() == {"faq/a.md": 1}


def test_chunk_id_is_stable_for_the_same_chunk_and_changes_with_text():
    # Step 1: the same chunk built twice, and a chunk with different text
    first = Document(page_content="Ships in 3 days.", metadata={"source_path": "faq/a.md", "chunk_index": 0})
    same = Document(page_content="Ships in 3 days.", metadata={"source_path": "faq/a.md", "chunk_index": 0})
    different = Document(page_content="Ships in 5 days.", metadata={"source_path": "faq/a.md", "chunk_index": 0})

    # Step 2: build ids
    # Step 3: same input gives the same id; different text gives a different id
    assert make_chunk_id(first) == make_chunk_id(same)
    assert make_chunk_id(first) != make_chunk_id(different)


# Cell 5: failures


async def test_ollama_down_keeps_the_old_chunks(tmp_path, monkeypatch):
    # Step 1: ingest a file successfully with the fake model
    knowledge = use_test_setup(monkeypatch, tmp_path)
    write_faq(knowledge, "returns.txt", "Returns are accepted within 30 days.")
    record_embedding_calls(monkeypatch)
    await ingest_faq_documents()

    # Step 2: the file changes, and this time the REAL embedding client points at a dead port
    write_faq(knowledge, "returns.txt", "Returns are accepted within 14 days.")
    monkeypatch.setattr("app.services.vector_store.create_embedding_model", real_create_embedding_model)
    monkeypatch.setattr("app.services.embedding_service.config.OLLAMA_BASE_URL", "http://127.0.0.1:1")

    # Step 3: ingestion stops with a clear error, and the old chunk is still there
    with pytest.raises(OllamaConnectionError):
        await ingest_faq_documents()
    assert stored_texts("faq/returns.txt") == ["Returns are accepted within 30 days."]


async def test_chromadb_down_during_ingestion_is_a_vector_store_error(tmp_path, monkeypatch):
    # Step 1: a file to ingest
    knowledge = use_test_setup(monkeypatch, tmp_path)
    write_faq(knowledge, "returns.txt", "Returns are accepted within 30 days.")

    # Step 2: ChromaDB cannot open
    def broken_chroma(**kwargs):
        raise RuntimeError("database file is locked")

    monkeypatch.setattr("app.services.vector_store.Chroma", broken_chroma)

    # Step 3: a clear VectorStoreError
    with pytest.raises(VectorStoreError):
        await ingest_faq_documents()


async def test_missing_faq_folder_stops_with_a_clear_error(tmp_path, monkeypatch):
    # Step 1: the knowledge folder exists, but there is no faq folder inside it
    knowledge = use_test_setup(monkeypatch, tmp_path)
    knowledge.mkdir(parents=True)

    # Step 2: ingest
    # Step 3: a directory error (not a crash)
    with pytest.raises(KnowledgeDirectoryError):
        await ingest_faq_documents()


# Cell 6: controlled reindex


async def test_reindex_without_confirm_refuses_and_keeps_data(tmp_path, monkeypatch):
    # Step 1: one file already stored
    knowledge = use_test_setup(monkeypatch, tmp_path)
    write_faq(knowledge, "returns.txt", "Returns are accepted within 30 days.")
    record_embedding_calls(monkeypatch)
    await ingest_faq_documents()

    # Step 2: try to reindex without confirm=True
    # Step 3: refused, and the stored data is unchanged
    with pytest.raises(KnowledgeError):
        await reindex_knowledge_base(confirm=False)
    assert stored_counts() == {"faq/returns.txt": 1}


async def test_reindex_with_confirm_rebuilds_and_drops_old_entries(tmp_path, monkeypatch):
    # Step 1: a file that will be removed from disk, but is still stored
    knowledge = use_test_setup(monkeypatch, tmp_path)
    write_faq(knowledge, "returns.txt", "Returns are accepted within 30 days.")
    record_embedding_calls(monkeypatch)
    await ingest_faq_documents()
    old_chunk = Document(
        page_content="An old policy that no longer exists.",
        metadata={"source": "old.md", "source_path": "faq/old.md", "document_type": "faq",
                  "ingested_at": "2026-01-01T00:00:00+00:00", "content_hash": "x", "chunk_index": 0},
    )
    await save_chunks([old_chunk], ["old-1"])
    assert "faq/old.md" in stored_counts()

    # Step 2: reindex with confirm=True
    report = await reindex_knowledge_base(confirm=True)

    # Step 3: the rebuilt store has only the files on disk
    # Example output: {"added": ["faq/returns.txt"], "stale": []}
    assert report["added"] == ["faq/returns.txt"]
    assert stored_counts() == {"faq/returns.txt": 1}
