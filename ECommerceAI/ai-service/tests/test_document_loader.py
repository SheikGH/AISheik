"""
Tests for app/services/document_loader.py

Each test uses a temporary knowledge folder, except the real-file test,
which reads the FAQ file checked in under ai-resources/faq/.
No Ollama calls.
"""

from datetime import datetime
from pathlib import Path

import pytest

from app.services.document_loader import classify_faq_file, load_faq_documents, stays_inside_folder
from app.services.exceptions import KnowledgeDirectoryError
from app.services.text_chunker import split_documents


def use_knowledge_dir(monkeypatch, folder):
    # The loader reads config from its own module, so patch that binding.
    monkeypatch.setattr("app.services.document_loader.config.KNOWLEDGE_DIR", folder)


# Cell 1: supported files and metadata


def test_txt_and_md_files_load_with_metadata(tmp_path, monkeypatch):
    # Step 1: fake data — one .md file and one .txt file inside faq/
    knowledge = tmp_path / "ai-resources"
    faq = knowledge / "faq"
    faq.mkdir(parents=True)
    (faq / "shipping-faq.md").write_text("Ships in 3 to 5 business days.", encoding="utf-8")
    (faq / "returns.txt").write_text("Returns are accepted within 30 days.", encoding="utf-8")
    use_knowledge_dir(monkeypatch, knowledge)

    # Step 2: load the folder
    result = load_faq_documents()

    # Step 3: both files are documents, and each one carries the source metadata
    by_name = {item.metadata["source"]: item for item in result["documents"]}
    assert set(by_name) == {"shipping-faq.md", "returns.txt"}
    assert result["errors"] == []
    assert result["duplicates"] == []
    shipping = by_name["shipping-faq.md"]
    assert shipping.page_content == "Ships in 3 to 5 business days."
    assert shipping.metadata["source_path"] == "faq/shipping-faq.md"
    assert shipping.metadata["document_type"] == "faq"
    assert len(shipping.metadata["content_hash"]) == 64
    datetime.fromisoformat(shipping.metadata["ingested_at"])


def test_a_nested_faq_file_keeps_its_relative_path(tmp_path, monkeypatch):
    # Step 1: fake data — a file in a subfolder
    knowledge = tmp_path / "ai-resources"
    orders = knowledge / "faq" / "orders"
    orders.mkdir(parents=True)
    (orders / "tracking.md").write_text("Use the tracking page with your order number.", encoding="utf-8")
    use_knowledge_dir(monkeypatch, knowledge)

    # Step 2: load
    result = load_faq_documents()

    # Step 3: the path is relative to the knowledge root, not a full disk path
    assert result["documents"][0].metadata["source_path"] == "faq/orders/tracking.md"
    assert result["documents"][0].metadata["source"] == "tracking.md"


# Cell 2: files we refuse


def test_other_file_types_and_other_folders_are_not_loaded(tmp_path, monkeypatch):
    # Step 1: fake data — a pdf in faq/, and a markdown file outside faq/
    knowledge = tmp_path / "ai-resources"
    faq = knowledge / "faq"
    documents = knowledge / "documents"
    faq.mkdir(parents=True)
    documents.mkdir()
    (faq / "picture.pdf").write_bytes(b"%PDF")
    (faq / "hours.md").write_text("Support is open on weekdays.", encoding="utf-8")
    (documents / "secret.md").write_text("This file is not in the FAQ folder.", encoding="utf-8")
    use_knowledge_dir(monkeypatch, knowledge)

    # Step 2: load
    result = load_faq_documents()

    # Step 3: only the FAQ markdown file is returned. The pdf is skipped, not an error.
    assert [item.metadata["source"] for item in result["documents"]] == ["hours.md"]
    assert result["errors"] == []


def test_a_path_outside_the_faq_folder_is_rejected(tmp_path):
    # Step 1: fake data — a text file that sits beside the FAQ folder
    knowledge = tmp_path / "ai-resources"
    faq = knowledge / "faq"
    faq.mkdir(parents=True)
    outside = tmp_path / "secret.txt"
    outside.write_text("do not load this", encoding="utf-8")

    # Step 2: classify that outside path directly
    kind, value = classify_faq_file(outside, faq, knowledge, "2026-01-01T00:00:00+00:00", set(), {})

    # Step 3: it is an error, and it does not become a document
    assert stays_inside_folder(outside, faq) is False
    assert kind == "error"
    assert value["reason"] == "File is outside the FAQ folder"


def test_missing_faq_folder_raises(tmp_path, monkeypatch):
    # Step 1: fake data — knowledge root with no faq folder
    knowledge = tmp_path / "ai-resources"
    knowledge.mkdir()
    use_knowledge_dir(monkeypatch, knowledge)

    # Step 2: load
    # Step 3: a missing folder is a hard error
    with pytest.raises(KnowledgeDirectoryError):
        load_faq_documents()


def test_empty_and_non_utf8_files_are_errors(tmp_path, monkeypatch):
    # Step 1: fake data — one blank file and one file that is not UTF-8
    knowledge = tmp_path / "ai-resources"
    faq = knowledge / "faq"
    faq.mkdir(parents=True)
    (faq / "blank.md").write_text("   \n", encoding="utf-8")
    (faq / "binary.txt").write_bytes(b"\xff\xfe not utf-8")
    (faq / "good.md").write_text("A readable answer.", encoding="utf-8")
    use_knowledge_dir(monkeypatch, knowledge)

    # Step 2: load
    result = load_faq_documents()

    # Step 3: the good file loads, and the two bad files are reported
    assert [item.metadata["source"] for item in result["documents"]] == ["good.md"]
    reasons = {item["source_path"]: item["reason"] for item in result["errors"]}
    assert reasons["faq/blank.md"] == "File is empty"
    assert reasons["faq/binary.txt"] == "File is not valid UTF-8 text"


# Cell 3: duplicates


def test_identical_text_is_a_duplicate(tmp_path, monkeypatch):
    # Step 1: fake data — two names, the same text. Sorted order keeps a.md.
    knowledge = tmp_path / "ai-resources"
    faq = knowledge / "faq"
    faq.mkdir(parents=True)
    (faq / "b.md").write_text("Same policy text.", encoding="utf-8")
    (faq / "a.md").write_text("Same policy text.", encoding="utf-8")
    use_knowledge_dir(monkeypatch, knowledge)

    # Step 2: load
    result = load_faq_documents()

    # Step 3: one document, and the later file points at the first
    assert [item.metadata["source_path"] for item in result["documents"]] == ["faq/a.md"]
    assert result["duplicates"] == [{"source_path": "faq/b.md", "same_as": "faq/a.md"}]


def test_the_same_file_is_classified_only_once(tmp_path):
    # Step 1: fake data — one file, classified twice with the same seen sets
    knowledge = tmp_path / "ai-resources"
    faq = knowledge / "faq"
    faq.mkdir(parents=True)
    path = faq / "once.txt"
    path.write_text("Load me once.", encoding="utf-8")
    seen_paths = set()
    seen_hashes = {}

    # Step 2: classify it twice
    first_kind, first_value = classify_faq_file(
        path, faq, knowledge, "2026-01-01T00:00:00+00:00", seen_paths, seen_hashes
    )
    second_kind, _second_value = classify_faq_file(
        path, faq, knowledge, "2026-01-01T00:00:00+00:00", seen_paths, seen_hashes
    )

    # Step 3: the first call is the document. The second call is skipped.
    assert first_kind == "document"
    assert first_value.metadata["source"] == "once.txt"
    assert second_kind == "skip"


# Cell 4: the real shipping FAQ file in the repo


def test_checked_in_shipping_faq_loads_and_splits(monkeypatch):
    # Step 1: the real ai-resources folder (repo root / ai-resources)
    knowledge = Path(__file__).resolve().parents[2] / "ai-resources"
    use_knowledge_dir(monkeypatch, knowledge)
    monkeypatch.setattr("app.services.text_chunker.config.CHUNK_SIZE", 500)
    monkeypatch.setattr("app.services.text_chunker.config.CHUNK_OVERLAP", 100)

    # Step 2: load, then split the shipping document
    result = load_faq_documents()
    shipping = next(item for item in result["documents"] if item.metadata["source"] == "shipping-faq.md")
    chunks = split_documents([shipping])

    # Step 3: the real shipping policy is present, and the chunk still names the source file
    assert shipping.metadata["source_path"] == "faq/shipping-faq.md"
    assert shipping.metadata["document_type"] == "faq"
    assert any("3 to 5 business days" in chunk.page_content for chunk in chunks)
    assert chunks[0].metadata["source"] == "shipping-faq.md"
    assert chunks[0].metadata["chunk_index"] == 0
