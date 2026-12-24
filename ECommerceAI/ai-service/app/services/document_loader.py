"""
Load FAQ text files for retrieval-augmented generation.

What this file does:
  1) Find files inside the configured FAQ folder
  2) Keep only .txt and .md, and refuse paths that leave that folder
  3) Read the text and attach source metadata
  4) Skip duplicate text and record files that cannot be read

Nothing here calls Ollama or writes to a vector database.
"""

# Cell 1: imports
import hashlib
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.documents import Document

from app import config
from app.services.exceptions import KnowledgeDirectoryError

# Why these two only: Phase A is plain text. Other types are ignored, not loaded.
ALLOWED_SUFFIXES = {".txt", ".md"}


# Cell 2: where the FAQ files live
# Example output: E:\...\ECommerceAI\ai-resources\faq
def get_faq_directory() -> Path:
    # Step 1: the knowledge root comes from config (KNOWLEDGE_DIR in .env)
    # Step 2: this phase reads only the faq subfolder
    return config.KNOWLEDGE_DIR / "faq"


# Cell 3: a resolved path must stay under the FAQ folder
def stays_inside_folder(path: Path, folder: Path) -> bool:
    # Step 1: resolve ".." and links so a file cannot pretend to be inside
    try:
        path.resolve().relative_to(folder.resolve())
    except (ValueError, OSError):
        return False

    # Step 2: relative_to succeeded, so the real path is inside the folder
    return True


# Cell 4: path relative to the knowledge root, using forward slashes
# Example output: "faq/shipping-faq.md"
def relative_source_path(path: Path, knowledge_dir: Path) -> str:
    # Step 1: prefer the path under the knowledge root
    try:
        return path.resolve().relative_to(knowledge_dir.resolve()).as_posix()
    except (ValueError, OSError):
        # Step 2: a rejected outside file has no safe relative path; keep the name only
        return path.name


# Cell 5: list every file under the FAQ folder, in a stable order
def list_faq_files(faq_dir: Path) -> list[Path]:
    # Step 1: files only (folders are not documents)
    files = [path for path in faq_dir.rglob("*") if path.is_file()]

    # Step 2: sort so duplicate handling always keeps the same first file
    files.sort(key=lambda item: item.as_posix().lower())
    return files


# Cell 6: read one FAQ file as UTF-8 text
# Example output: ("Standard shipping takes 3 to 5 business days.", None)
# On failure: (None, "File is empty")
def read_faq_text(path: Path) -> tuple[str | None, str | None]:
    # Step 1: FAQ files are plain UTF-8 text
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return None, "File is not valid UTF-8 text"
    except OSError:
        return None, "File could not be read"

    # Step 2: a blank file has nothing to retrieve later
    if not text.strip():
        return None, "File is empty"

    return text, None


# Cell 7: metadata that every document and every later chunk must keep
def build_document_metadata(path: Path, knowledge_dir: Path, text: str, ingested_at: str) -> dict:
    # Step 1: identity is the path relative to the knowledge root
    source_path = relative_source_path(path, knowledge_dir)

    # Step 2: hash the exact text so a later load can see that nothing changed
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

    # Step 3: these fields travel with the document
    return {
        "source": path.name,
        "source_path": source_path,
        "document_type": "faq",
        "ingested_at": ingested_at,
        "content_hash": content_hash,
    }


# Cell 8: turn valid text into a document, or mark identical text as a duplicate
def document_from_text(path: Path, knowledge_dir: Path, text: str, ingested_at: str, seen_hashes: dict):
    # Step 1: build the metadata, including the content hash
    metadata = build_document_metadata(path, knowledge_dir, text, ingested_at)

    # Step 2: the same text under another filename is a duplicate — keep the first one
    previous = seen_hashes.get(metadata["content_hash"])
    if previous:
        return "duplicate", {"source_path": metadata["source_path"], "same_as": previous}

    # Step 3: remember this hash and return the LangChain document
    seen_hashes[metadata["content_hash"]] = metadata["source_path"]
    return "document", Document(page_content=text, metadata=metadata)


# Cell 9: decide what one path is (skip, error, duplicate, or document)
def classify_faq_file(path: Path, faq_dir: Path, knowledge_dir: Path, ingested_at: str, seen_paths: set, seen_hashes: dict):
    # Step 1: other file types are ignored (pdf, images, and so on)
    if path.suffix.lower() not in ALLOWED_SUFFIXES:
        return "skip", None

    # Step 2: a link that escapes the FAQ folder is an error, not a document
    if not stays_inside_folder(path, faq_dir):
        return "error", {"source_path": path.name, "reason": "File is outside the FAQ folder"}

    # Step 3: the same real file can show up twice. Load it once.
    resolved = str(path.resolve())
    if resolved in seen_paths:
        return "skip", None
    seen_paths.add(resolved)

    # Step 4: read the text, then accept it or record a duplicate
    text, reason = read_faq_text(path)
    if reason:
        source_path = relative_source_path(path, knowledge_dir)
        return "error", {"source_path": source_path, "reason": reason}

    return document_from_text(path, knowledge_dir, text, ingested_at, seen_hashes)


# Cell 10: load every FAQ document
# Example output: {"documents": [Document(...)], "errors": [], "duplicates": []}
def load_faq_documents() -> dict:
    # Step 1: the FAQ folder must exist. One missing folder stops the load.
    faq_dir = get_faq_directory()
    if not faq_dir.is_dir():
        raise KnowledgeDirectoryError(f"FAQ folder not found: {faq_dir}")

    # Step 2: one timestamp for this whole load
    ingested_at = datetime.now(timezone.utc).isoformat()
    documents = []
    errors = []
    duplicates = []
    seen_paths = set()
    seen_hashes = {}

    # Step 3: classify each file. One bad file does not stop the others.
    for path in list_faq_files(faq_dir):
        kind, value = classify_faq_file(
            path, faq_dir, config.KNOWLEDGE_DIR, ingested_at, seen_paths, seen_hashes
        )
        if kind == "document":
            documents.append(value)
        elif kind == "error":
            errors.append(value)
        elif kind == "duplicate":
            duplicates.append(value)

    # Step 4: documents are the text we can split next
    return {"documents": documents, "errors": errors, "duplicates": duplicates}
