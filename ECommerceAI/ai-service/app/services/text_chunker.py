"""
Split FAQ documents into overlapping character chunks.

A whole file mixes many topics. Search works better on one short piece
that matches the question, so each document is cut before it is stored.

Chunk size is the maximum number of characters in one piece.
Chunk overlap is how many ending characters are repeated at the start of
the next piece, so a sentence that sits on the cut is not lost.

Smaller pieces match a question more tightly. Pieces that are too small
lose the surrounding rule. These 500 / 100 values are a learning start.
"""

# Cell 1: imports
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import config
from app.services.exceptions import KnowledgeError


# Cell 2: build the splitter from config
def create_text_splitter() -> RecursiveCharacterTextSplitter:
    # Step 1: size and overlap come from config.py (CHUNK_SIZE, CHUNK_OVERLAP in .env)
    chunk_size = config.CHUNK_SIZE
    chunk_overlap = config.CHUNK_OVERLAP

    # Step 2: overlap must be smaller than the chunk, or the window never moves forward
    if chunk_size <= 0:
        raise KnowledgeError("Chunk size must be greater than 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise KnowledgeError("Chunk overlap must be zero or greater, and smaller than the chunk size")

    # Step 3: try a paragraph break, then a line, then a space, before cutting a word
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


# Cell 3: number the pieces of each source file, starting at 0
def add_chunk_indexes(chunks: list[Document]) -> list[Document]:
    # Step 1: count chunks per source file, in the order the splitter returned them
    counts = {}
    for chunk in chunks:
        source_path = str(chunk.metadata.get("source_path", ""))
        index = counts.get(source_path, 0)
        chunk.metadata["chunk_index"] = index
        counts[source_path] = index + 1

    # Step 2: the same list, now with chunk_index on every piece
    return chunks


# Cell 4: split documents and keep their source metadata
# Example: one 1,200-character file, size 500, overlap 100 -> several chunks
def split_documents(documents: list[Document]) -> list[Document]:
    # Step 1: build the splitter (checks the size and overlap)
    splitter = create_text_splitter()

    # Step 2: split. Each chunk copies the document metadata (source, path, type, time).
    chunks = splitter.split_documents(documents)

    # Step 3: add chunk_index so piece 0, piece 1, ... stay tied to the same file
    return add_chunk_indexes(chunks)
