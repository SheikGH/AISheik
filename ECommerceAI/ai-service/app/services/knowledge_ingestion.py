"""
Put FAQ chunks into ChromaDB (RAG Phase B). Incremental and duplicate-safe.

For each FAQ file:
  1) Load and split it (Phase A)
  2) Give every chunk a stable id made from its file, position and text
  3) Compare those ids with the ids Chroma already has for that file
  4) If they match, do nothing (no embedding, no write)
  5) Otherwise embed and save only the NEW chunks
  6) Save first, then delete the old chunks the file no longer produces

So a failed embedding never removes old data, and running ingestion twice
does not create duplicates.

Files removed from disk are NOT deleted automatically. They are reported as
"stale" so you can delete them on purpose with delete_document().
A full rebuild happens only through reindex_knowledge_base(confirm=True).
"""

# Cell 1: imports
import hashlib

from langchain_core.documents import Document

from app.services.document_loader import get_faq_directory, load_faq_documents
from app.services.exceptions import KnowledgeDirectoryError, KnowledgeError
from app.services.text_chunker import split_documents
from app.services.vector_store import (
    delete_chunks,
    delete_whole_collection,
    get_stored_chunk_ids,
    save_chunks,
    summarize_stored_documents,
)


# Cell 2: a stable id for one chunk
# Same file + same position + same text -> same id, so saving again does not make a copy
# Example output: "9c1e4d...": a 64-character hex string
def make_chunk_id(chunk: Document) -> str:
    # Step 1: join the parts that define this chunk
    raw = f"{chunk.metadata['source_path']}|{chunk.metadata['chunk_index']}|{chunk.page_content}"

    # Step 2: hash them into a fixed-length id
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# Cell 3: split one document and give each piece its id
def prepare_chunks(document: Document) -> tuple[list[Document], list[str]]:
    # Step 1: split (no Ollama call, so this is cheap)
    chunks = split_documents([document])

    # Step 2: one id per chunk, in the same order
    ids = [make_chunk_id(chunk) for chunk in chunks]
    return chunks, ids


# Cell 4: index one FAQ document. Returns "added", "updated" or "unchanged".
async def index_document(document: Document) -> str:
    # Step 1: the source path is the identity of this file in the database
    source_path = document.metadata["source_path"]

    # Step 2: split and compute the ids for the current file content
    chunks, ids = prepare_chunks(document)

    # Step 3: ask Chroma which chunks this file already has
    stored_ids = set(get_stored_chunk_ids(source_path))

    # Step 4: same ids means same content, so there is nothing to do
    if stored_ids == set(ids):
        return "unchanged"

    # Step 5: embed and save only the chunks Chroma does not have yet
    new_pairs = [(chunk, chunk_id) for chunk, chunk_id in zip(chunks, ids) if chunk_id not in stored_ids]
    await save_chunks([pair[0] for pair in new_pairs], [pair[1] for pair in new_pairs])

    # Step 6: now remove the old chunks this file no longer produces
    wanted_ids = set(ids)
    old_ids = [stored_id for stored_id in stored_ids if stored_id not in wanted_ids]
    delete_chunks(old_ids)

    # Step 7: a file with no stored chunks before is "added"; otherwise it is "updated"
    if not stored_ids:
        return "added"
    return "updated"


# Cell 5: index every FAQ file and return a report
# Example output: {"added": ["faq/shipping-faq.md"], "updated": [], "unchanged": [], "errors": [], ...}
async def ingest_faq_documents() -> dict:
    # Step 1: load the FAQ files (Phase A). A missing folder raises KnowledgeDirectoryError.
    loaded = load_faq_documents()

    # Step 2: index each good document and sort it into the report
    report = {
        "added": [],
        "updated": [],
        "unchanged": [],
        "errors": loaded["errors"],
        "duplicates": loaded["duplicates"],
        "stale": [],
    }
    for document in loaded["documents"]:
        outcome = await index_document(document)
        report[outcome].append(document.metadata["source_path"])

    # Step 3: stored files that are no longer loaded. They are reported, not deleted.
    loaded_paths = {document.metadata["source_path"] for document in loaded["documents"]}
    for item in summarize_stored_documents():
        if item["source_path"] not in loaded_paths:
            report["stale"].append(item["source_path"])

    # Step 4: return the report
    return report


# Cell 6: delete one file's chunks from the database (not from disk)
# Example: delete_document("faq/returns.txt") -> 2  (two chunks removed)
def delete_document(source_path: str) -> int:
    # Step 1: refuse an empty path
    if not source_path or not source_path.strip():
        raise KnowledgeError("source_path must not be empty")

    # Step 2: find the chunks stored for that file
    ids = get_stored_chunk_ids(source_path.strip())

    # Step 3: nothing stored means nothing to delete (returns 0)
    if not ids:
        return 0

    # Step 4: delete them and report how many were removed
    delete_chunks(ids)
    return len(ids)


# Cell 7: full rebuild. Only runs when confirm is True, never at startup.
async def reindex_knowledge_base(confirm: bool) -> dict:
    # Step 1: refuse unless the caller says yes on purpose
    if confirm is not True:
        raise KnowledgeError("Re-indexing deletes every stored chunk. Run again with confirm=True.")

    # Step 2: check the FAQ folder before deleting anything, so a missing folder cannot wipe the store
    if not get_faq_directory().is_dir():
        raise KnowledgeDirectoryError(f"FAQ folder not found: {get_faq_directory()}")

    # Step 3: drop the collection, then rebuild it from the FAQ files
    delete_whole_collection()
    return await ingest_faq_documents()
