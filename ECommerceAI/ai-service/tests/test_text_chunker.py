"""
Tests for app/services/text_chunker.py

The splitter is the real RecursiveCharacterTextSplitter.
Tests set chunk size and overlap on the config the chunker reads.
"""

import pytest
from langchain_core.documents import Document

from app.services.exceptions import KnowledgeError
from app.services.text_chunker import create_text_splitter, split_documents


def use_chunk_settings(monkeypatch, chunk_size, chunk_overlap):
    monkeypatch.setattr("app.services.text_chunker.config.CHUNK_SIZE", chunk_size)
    monkeypatch.setattr("app.services.text_chunker.config.CHUNK_OVERLAP", chunk_overlap)


def faq_document(text, source_path):
    return Document(
        page_content=text,
        metadata={
            "source": source_path.split("/")[-1],
            "source_path": source_path,
            "document_type": "faq",
            "ingested_at": "2026-01-01T00:00:00+00:00",
            "content_hash": "abc",
        },
    )


# Cell 1: chunk settings


def test_default_splitter_uses_the_learning_sizes(monkeypatch):
    # Step 1: the learning defaults
    use_chunk_settings(monkeypatch, 500, 100)

    # Step 2: build the splitter
    splitter = create_text_splitter()

    # Step 3: size is 500 characters and overlap is 100 characters
    assert splitter._chunk_size == 500
    assert splitter._chunk_overlap == 100


def test_overlap_must_be_smaller_than_chunk_size(monkeypatch):
    # Step 1: overlap equal to the chunk size cannot move forward
    use_chunk_settings(monkeypatch, 100, 100)

    # Step 2: build the splitter
    # Step 3: the settings are rejected
    with pytest.raises(KnowledgeError):
        create_text_splitter()


def test_chunk_size_must_be_positive(monkeypatch):
    # Step 1: a zero chunk size is not a usable piece
    use_chunk_settings(monkeypatch, 0, 0)

    # Step 2: build the splitter
    # Step 3: the settings are rejected
    with pytest.raises(KnowledgeError):
        create_text_splitter()


# Cell 2: splitting real text


def test_long_text_is_split_with_overlap_and_keeps_metadata(monkeypatch):
    # Step 1: fake data — 1,200 identical characters, so the cut has no spaces to prefer
    use_chunk_settings(monkeypatch, 500, 100)
    document = faq_document("a" * 1200, "faq/shipping-faq.md")

    # Step 2: split
    chunks = split_documents([document])

    # Step 3: several pieces, each within the size, with the source metadata copied
    assert len(chunks) >= 2
    assert all(len(chunk.page_content) <= 500 for chunk in chunks)
    assert chunks[1].page_content[:100] == chunks[0].page_content[-100:]
    assert chunks[0].metadata["source"] == "shipping-faq.md"
    assert chunks[0].metadata["source_path"] == "faq/shipping-faq.md"
    assert chunks[0].metadata["document_type"] == "faq"
    assert chunks[0].metadata["ingested_at"] == "2026-01-01T00:00:00+00:00"
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(len(chunks)))


def test_a_short_document_stays_one_chunk(monkeypatch):
    # Step 1: fake data — shorter than the chunk size
    use_chunk_settings(monkeypatch, 500, 100)
    document = faq_document("Returns are accepted within 30 days.", "faq/returns.txt")

    # Step 2: split
    chunks = split_documents([document])

    # Step 3: one piece, still the full sentence, index 0
    assert len(chunks) == 1
    assert chunks[0].page_content == "Returns are accepted within 30 days."
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[0].metadata["source_path"] == "faq/returns.txt"


def test_each_source_file_numbers_its_own_chunks(monkeypatch):
    # Step 1: fake data — two files that each need more than one chunk
    use_chunk_settings(monkeypatch, 500, 100)
    documents = [
        faq_document("a" * 600, "faq/a.md"),
        faq_document("b" * 600, "faq/b.md"),
    ]

    # Step 2: split
    chunks = split_documents(documents)

    # Step 3: each file has its own chunk_index starting at 0, and the text stays with that file
    by_source = {}
    for chunk in chunks:
        by_source.setdefault(chunk.metadata["source_path"], []).append(chunk)
    assert [chunk.metadata["chunk_index"] for chunk in by_source["faq/a.md"]][0] == 0
    assert [chunk.metadata["chunk_index"] for chunk in by_source["faq/b.md"]][0] == 0
    assert len(by_source["faq/a.md"]) >= 2
    assert by_source["faq/a.md"][0].page_content.startswith("a")
    assert by_source["faq/b.md"][0].page_content.startswith("b")
