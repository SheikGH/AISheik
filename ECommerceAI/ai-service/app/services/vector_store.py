"""
ChromaDB storage for FAQ chunks (RAG Phase B).

ChromaDB is a vector database. It keeps everything in a folder on disk
(ai-service/data/chroma/), so the data survives a restart.

For each chunk it keeps:
  - the text
  - the embedding (the vector made from that text)
  - the metadata (source filename, source path, chunk index, hash, time)

Every chunk has an id. Saving a chunk with an id that already exists updates
that row instead of adding a copy, so the same chunk is never stored twice.

What this file does:
  1) Open (or create) the collection in the persistent folder
  2) Save chunks (Chroma embeds them with nomic-embed-text, then writes them)
  3) Read the ids and metadata stored for one file, or for all files
  4) Delete chunks, or the whole collection (used only by controlled re-indexing)
  5) Report health without crashing

Nothing here runs automatically at startup. Ingestion is in knowledge_ingestion.py.
"""

# Cell 1: imports
import asyncio
import logging
from pathlib import Path

import httpx
from langchain_chroma import Chroma
from langchain_core.documents import Document
from ollama import ResponseError

from app import config
from app.services.embedding_service import create_embedding_model, to_ollama_error
from app.services.exceptions import VectorIndexOutdatedError, VectorStoreError

logger = logging.getLogger(__name__)


# Cell 2: the database folder
# Example output: E:\...\ai-service\data\chroma
def get_chroma_directory() -> Path:
    # Step 1: config.CHROMA_DIR is already an absolute path (set in config.py)
    folder = config.CHROMA_DIR

    # Step 2: create the folder on the first run; later runs reuse it
    folder.mkdir(parents=True, exist_ok=True)
    return folder


# Cell 3: open the collection (creates it if it is missing)
# Why cosine: cosine similarity compares the direction of two vectors, which is what text
#   embeddings are designed for. Chroma's default (l2) gives scores that are not 0-to-1 similarities.
INDEX_SPACE = "cosine"
# Collection metadata written only when chunks are saved. Absent on older collections.
EMBEDDING_MODEL_METADATA_KEY = "embedding_model"
EMBEDDING_DIMENSIONS_METADATA_KEY = "embedding_dimensions"


# Example: Chroma(collection_name="ecommerce_faq", persist_directory=".../data/chroma")
def open_collection_without_checks() -> Chroma:
    # Step 1: open ChromaDB in the persistent folder with the embedding model attached
    #   why the model is attached: Chroma uses it to turn the saved text into vectors
    try:
        folder = get_chroma_directory()
        store = Chroma(
            collection_name=config.CHROMA_COLLECTION_NAME,
            embedding_function=create_embedding_model(),
            persist_directory=str(folder),
            collection_configuration={"hnsw": {"space": INDEX_SPACE}},
        )
    # Step 2: any failure here means the database cannot be used right now
    except Exception as error:
        logger.error("ChromaDB could not be opened: %s", error)
        raise VectorStoreError("ChromaDB is unavailable") from error

    # Step 3: return the open collection (its metric may still be old; see open_vector_store)
    return store


# Cell 4: which distance metric the stored index was built with
# Why: an existing collection keeps its original metric even when we ask for cosine,
#   so we read it back and refuse to search with the wrong scores
def read_index_space(store: Chroma) -> str | None:
    # Step 1: the Chroma wrapper keeps the real collection in a private attribute
    try:
        return store._collection.configuration["hnsw"]["space"]
    except (KeyError, TypeError, AttributeError) as error:
        raise VectorStoreError("ChromaDB index settings could not be read") from error


# Example: open_vector_store() -> Chroma object using cosine distance
def open_vector_store() -> Chroma:
    # Step 1: open the collection
    store = open_collection_without_checks()

    # Step 2: an old index (for example l2 from Phase B) must be rebuilt before it can be searched
    space = read_index_space(store)
    if space != INDEX_SPACE:
        raise VectorIndexOutdatedError(
            f"The stored index uses '{space}' distance, but retrieval needs '{INDEX_SPACE}'. "
            "Rebuild it with: python -m scripts.ingest_faq --reindex --confirm"
        )

    # Step 3: a stamped collection must use the configured embedding model.
    #   A collection with no stamp remains searchable.
    assert_embedding_identity(store)

    # Step 4: return the ready collection
    return store


def read_collection_metadata(store: Chroma) -> dict:
    # Step 1: collection metadata is separate from each chunk's metadata
    try:
        metadata = store._collection.metadata
    except AttributeError as error:
        raise VectorStoreError("ChromaDB collection metadata could not be read") from error
    return dict(metadata or {})


def assert_embedding_identity(store: Chroma) -> None:
    # Step 1: no stamp means this collection was built before model identity was recorded
    metadata = read_collection_metadata(store)
    stored_model = str(metadata.get(EMBEDDING_MODEL_METADATA_KEY) or "").strip()
    if not stored_model:
        return

    # Step 2: a different embedding model must not search these vectors
    configured_model = config.EMBEDDING_MODEL.strip()
    if stored_model != configured_model:
        raise VectorIndexOutdatedError(
            f"The stored index was built with embedding model '{stored_model}', "
            f"but retrieval is configured for '{configured_model}'. "
            "Rebuild it with: python -m scripts.ingest_faq --reindex --confirm"
        )


def read_stored_embedding_dimension(store: Chroma) -> int:
    # Step 1: one saved vector is enough to record the width. Do not use the chat model.
    try:
        found = store._collection.get(limit=1, include=["embeddings"])
    except Exception as error:
        raise VectorStoreError("ChromaDB could not read an embedding") from error

    embeddings = found.get("embeddings")
    if embeddings is None or len(embeddings) < 1:
        raise VectorStoreError("ChromaDB saved chunks without an embedding")
    return len(embeddings[0])


def stamp_embedding_identity(store: Chroma) -> None:
    # Step 1: leave a matching stamp unchanged
    metadata = read_collection_metadata(store)
    stored_model = str(metadata.get(EMBEDDING_MODEL_METADATA_KEY) or "").strip()
    configured_model = config.EMBEDDING_MODEL.strip()
    if stored_model == configured_model and metadata.get(EMBEDDING_DIMENSIONS_METADATA_KEY) not in (None, ""):
        return
    if stored_model and stored_model != configured_model:
        raise VectorIndexOutdatedError(
            f"The stored index was built with embedding model '{stored_model}', "
            f"but retrieval is configured for '{configured_model}'. "
            "Rebuild it with: python -m scripts.ingest_faq --reindex --confirm"
        )

    # Step 2: record the embedding role that just wrote the vectors, plus their width
    updated = dict(metadata)
    updated[EMBEDDING_MODEL_METADATA_KEY] = configured_model
    updated[EMBEDDING_DIMENSIONS_METADATA_KEY] = read_stored_embedding_dimension(store)
    try:
        store._collection.modify(metadata=updated)
    except Exception as error:
        raise VectorStoreError("ChromaDB could not record the embedding model") from error


# Cell 5: read the ids stored for one source file
# Example output: ["3f9a...", "b71c..."]  (empty list when the file is not stored)
def get_stored_chunk_ids(source_path: str) -> list[str]:
    # Step 1: open the collection
    store = open_vector_store()

    # Step 2: ask for every chunk whose metadata points at this file
    try:
        found = store.get(where={"source_path": source_path}, include=["metadatas"])
    except Exception as error:
        raise VectorStoreError("ChromaDB could not read stored chunks") from error

    # Step 3: return the ids
    return found["ids"]


# Cell 6: save chunks with their ids
async def save_chunks(chunks: list[Document], ids: list[str]) -> None:
    # Step 1: nothing to save, nothing to call
    if not chunks:
        return

    # Step 2: open the collection and split the chunks into the parts Chroma needs
    store = open_vector_store()
    texts = [chunk.page_content for chunk in chunks]
    metadatas = [chunk.metadata for chunk in chunks]

    # Step 3: Chroma embeds the texts, then writes text + vector + metadata.
    #   why a thread: the Ollama and Chroma calls block, so the web server keeps answering other requests
    try:
        await asyncio.to_thread(store.add_texts, texts, metadatas=metadatas, ids=ids)
        await asyncio.to_thread(stamp_embedding_identity, store)

    # Step 4: Ollama problems keep their own clear error types
    except (ResponseError, ConnectionError, httpx.HTTPError) as error:
        raise to_ollama_error(error) from error

    # Step 5: identity and storage errors already have a clear message
    except VectorStoreError:
        raise

    # Step 6: any other failure is a storage problem
    except Exception as error:
        raise VectorStoreError("ChromaDB could not save chunks") from error


# Cell 7: remove chunks by id
def delete_chunks(ids: list[str]) -> None:
    # Step 1: nothing to remove
    if not ids:
        return

    # Step 2: open the collection and delete those ids
    store = open_vector_store()
    try:
        store.delete(ids=ids)
    except Exception as error:
        raise VectorStoreError("ChromaDB could not delete chunks") from error


# Cell 8: read the metadata of every stored chunk
def read_all_metadata() -> list[dict]:
    # Step 1: open the collection
    store = open_vector_store()

    # Step 2: ask for all metadata (the text and vectors are not needed here)
    try:
        found = store.get(include=["metadatas"])
    except Exception as error:
        raise VectorStoreError("ChromaDB could not read stored chunks") from error

    # Step 3: return the list of metadata dicts (empty when nothing is stored)
    return found["metadatas"] or []


# Cell 9: one summary line per stored source file
# Example output: [{"source_path": "faq/shipping-faq.md", "chunk_count": 2, ...}]
def summarize_stored_documents() -> list[dict]:
    # Step 1: read the metadata of every chunk
    metadatas = read_all_metadata()

    # Step 2: group chunks by source_path and count them
    summary = {}
    for item in metadatas:
        path = item["source_path"]
        if path not in summary:
            summary[path] = {
                "source": item["source"],
                "source_path": path,
                "document_type": item["document_type"],
                "ingested_at": item["ingested_at"],
                "content_hash": item["content_hash"],
                "chunk_count": 0,
            }
        summary[path]["chunk_count"] += 1

    # Step 3: sort by path so the list is always in the same order
    return [summary[key] for key in sorted(summary)]


# Cell 10: delete the whole collection (only the controlled reindex calls this)
# Why the unchecked open: an outdated index must still be deletable so it can be rebuilt
def delete_whole_collection() -> None:
    # Step 1: open the collection so we know its name
    store = open_collection_without_checks()

    # Step 2: drop it; the next open creates an empty one with the current settings
    try:
        store.delete_collection()
    except Exception as error:
        raise VectorStoreError("ChromaDB could not delete the collection") from error


# Cell 11: load every stored chunk with its Chroma id (used by BM25 and hybrid fusion)
# Example output: [{"chunk_id": "9c1e...", "content": "Standard shipping...", "source_path": "faq/shipping-faq.md", ...}]
def load_stored_chunks(metadata_filter: dict | None = None) -> list[dict]:
    # Step 1: open the collection
    store = open_vector_store()

    # Step 2: read texts, metadata, and ids (vectors are not needed for BM25)
    try:
        if metadata_filter:
            found = store.get(where=metadata_filter, include=["documents", "metadatas"])
        else:
            found = store.get(include=["documents", "metadatas"])
    except Exception as error:
        raise VectorStoreError("ChromaDB could not read stored chunks") from error

    # Step 3: zip ids with text and metadata into plain dictionaries
    ids = found.get("ids") or []
    documents = found.get("documents") or []
    metadatas = found.get("metadatas") or []
    chunks = []
    for chunk_id, content, metadata in zip(ids, documents, metadatas):
        item = dict(metadata or {})
        item["chunk_id"] = chunk_id
        item["content"] = content or ""
        chunks.append(item)

    # Step 4: return the flat list (empty when the collection has no chunks)
    return chunks


# Cell 12: semantic search by vector (retrieval uses this in Phase C / Advanced RAG Step 2)
# Example output: [(Document(...shipping chunk...), 0.82, "9c1e..."), ...]  (best first)
# Why optional metadata_filter: Advanced RAG can limit search to document_type / source_path.
async def search_chunks_by_vector(
    vector: list[float],
    k: int,
    metadata_filter: dict | None = None,
) -> list[tuple[Document, float, str]]:
    # Step 1: open the collection (fails clearly if the index is outdated)
    store = open_vector_store()

    # Step 2: nothing useful to return when k is invalid or the collection is empty
    if k < 1:
        return []
    try:
        stored_count = store._collection.count()
    except Exception as error:
        raise VectorStoreError("ChromaDB could not search") from error
    if stored_count < 1:
        return []
    # Why clamp: asking for more neighbors than stored rows can fail on some Chroma builds
    request_k = min(k, stored_count)

    # Step 3: ask Chroma for the closest chunks, optionally filtered by metadata.
    #   why a thread: the search is blocking, so the web server keeps answering other requests
    #   why _collection.query: it returns ids alongside documents (needed for hybrid fusion)
    def run_query():
        query_kwargs = {
            "query_embeddings": [vector],
            "n_results": request_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if metadata_filter:
            query_kwargs["where"] = metadata_filter
        return store._collection.query(**query_kwargs)

    try:
        raw = await asyncio.to_thread(run_query)
    except Exception as error:
        raise VectorStoreError("ChromaDB could not search") from error

    # Step 4: unpack the first (and only) query result group
    ids = (raw.get("ids") or [[]])[0]
    documents = (raw.get("documents") or [[]])[0]
    metadatas = (raw.get("metadatas") or [[]])[0]
    distances = (raw.get("distances") or [[]])[0]

    # Step 5: convert cosine distance to similarity (1 = same direction) and keep the chunk id
    pairs = []
    for chunk_id, content, metadata, distance in zip(ids, documents, metadatas, distances):
        document = Document(page_content=content or "", metadata=dict(metadata or {}))
        similarity = 1.0 - float(distance)
        pairs.append((document, similarity, chunk_id))
    return pairs


# Cell 13: health check (never raises; it reports the problem instead)
# Example output: {"chroma_status": "ok", "collection": "ecommerce_faq", "document_count": 1, "chunk_count": 2}
def check_vector_store_health() -> dict:
    # Step 1: try to open the collection and count what is in it
    try:
        summary = summarize_stored_documents()

    # Step 2: an outdated index is a different fix from a broken database
    except VectorIndexOutdatedError:
        return {
            "chroma_status": "needs_reindex",
            "collection": config.CHROMA_COLLECTION_NAME,
            "document_count": 0,
            "chunk_count": 0,
        }

    # Step 3: if it fails, report it as unavailable with zero counts
    except VectorStoreError:
        return {
            "chroma_status": "unavailable",
            "collection": config.CHROMA_COLLECTION_NAME,
            "document_count": 0,
            "chunk_count": 0,
        }

    # Step 4: report the counts. The folder path is not returned to the API.
    return {
        "chroma_status": "ok",
        "collection": config.CHROMA_COLLECTION_NAME,
        "document_count": len(summary),
        "chunk_count": sum(item["chunk_count"] for item in summary),
    }
