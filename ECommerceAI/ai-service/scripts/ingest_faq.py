"""
Load FAQ files into ChromaDB (RAG Phase B). Run this from the ai-service folder.

  python -m scripts.ingest_faq
      Add new FAQ files and update changed ones. Unchanged files are skipped.

  python -m scripts.ingest_faq --reindex --confirm
      Delete every stored chunk first, then rebuild from the FAQ files.
      Use this after changing CHUNK_SIZE, CHUNK_OVERLAP or EMBEDDING_MODEL.
"""

# Cell 1: imports
import argparse
import asyncio
import json
import sys

from app.services.exceptions import KnowledgeError, OllamaServiceError, VectorStoreError
from app.services.knowledge_ingestion import ingest_faq_documents, reindex_knowledge_base
from app.services.vector_store import check_vector_store_health


# Cell 2: read the command-line options
def read_options() -> argparse.Namespace:
    # Step 1: define the two switches
    parser = argparse.ArgumentParser(description="Load FAQ files into ChromaDB.")
    parser.add_argument("--reindex", action="store_true", help="delete everything, then rebuild")
    parser.add_argument("--confirm", action="store_true", help="required together with --reindex")

    # Step 2: read what the user typed
    return parser.parse_args()


# Cell 3: run the requested operation
async def run_operation(options: argparse.Namespace) -> dict:
    # Step 1: full rebuild (needs --confirm, checked inside the function)
    if options.reindex:
        return await reindex_knowledge_base(confirm=options.confirm)

    # Step 2: normal incremental ingestion
    return await ingest_faq_documents()


# Cell 4: main: run, print the report, then print the health
def main() -> int:
    # Step 1: read options
    options = read_options()

    # Step 2: run the operation and turn known problems into a readable message
    try:
        report = asyncio.run(run_operation(options))
    except (KnowledgeError, OllamaServiceError, VectorStoreError) as error:
        print(f"Stopped: {error}")
        return 1

    # Step 3: print the report and the database health
    print(json.dumps(report, indent=2))
    print(json.dumps(check_vector_store_health(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
