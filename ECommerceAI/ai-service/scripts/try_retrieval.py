"""
Try retrieval from the command line (RAG Phase C). Run from ai-service/.

  python -m scripts.try_retrieval "How can I reset my password?"
      Show the matches that pass RETRIEVAL_MIN_SCORE (what the chat would use).

  python -m scripts.try_retrieval --all-scores "Write me a poem about the sea"
      Show the best scores BEFORE the threshold. Use this to tune RETRIEVAL_MIN_SCORE.
"""

# Cell 1: imports
import argparse
import asyncio
import sys

from app.services.embedding_service import embed_question
from app.services.exceptions import OllamaServiceError, VectorStoreError
from app.services.retrieval_service import resolve_top_k, retrieve_relevant_chunks
from app.services.vector_store import search_chunks_by_vector


# Cell 2: read the command-line options
def read_options() -> argparse.Namespace:
    # Step 1: one or more questions, and the optional --all-scores switch
    parser = argparse.ArgumentParser(description="Try semantic retrieval on FAQ questions.")
    parser.add_argument("questions", nargs="+", help="customer questions to try")
    parser.add_argument("--all-scores", action="store_true", help="show scores before the threshold")

    # Step 2: read what was typed
    return parser.parse_args()


# Cell 3: print one line per match, e.g. "  0.812  faq/shipping-faq.md  | Standard shipping takes..."
def print_matches(matches: list[dict]) -> None:
    # Step 1: nothing above the threshold means "not in the knowledge documents"
    if not matches:
        print("  (no relevant chunks found)")
        return

    # Step 2: one line per match
    for match in matches:
        snippet = match["content"][:70].replace("\n", " ")
        print(f"  {match['score']:.3f}  {match['source_path']}  | {snippet}")


# Cell 4: run one question, showing either the threshold result or every score
async def show_question(question: str, all_scores: bool) -> None:
    # Step 1: print the question
    print(f"\nQ: {question}")

    # Step 2a: normal mode, the same result the chat would get
    if not all_scores:
        print_matches(await retrieve_relevant_chunks(question))
        return

    # Step 2b: tuning mode, every score from the best top_k matches, no threshold
    vector = await embed_question(question.strip())
    pairs = await search_chunks_by_vector(vector, resolve_top_k(None))
    print_matches(
        [
            {
                "content": doc.page_content,
                "source_path": doc.metadata["source_path"],
                "score": score,
            }
            for doc, score, _chunk_id in pairs
        ]
    )


# Cell 5: main
def main() -> int:
    # Step 1: read options
    options = read_options()

    # Step 2: run each question; known problems stop with a readable message
    try:
        for question in options.questions:
            asyncio.run(show_question(question, options.all_scores))
    except (ValueError, OllamaServiceError, VectorStoreError) as error:
        print(f"Stopped: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
