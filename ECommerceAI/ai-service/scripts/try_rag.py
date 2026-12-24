"""
Try a grounded answer from the command line (RAG Phase D). Run from ai-service/.

  python -m scripts.try_rag "How long does standard shipping take?"
      Print the answer from llama3.2:3b, then the source files it was given.

  python -m scripts.try_rag "Do you sell shoes?"
      Shows the fixed "not found" reply. The model is not called in this case.
"""

# Cell 1: imports
import argparse
import asyncio
import sys

from app.services.exceptions import OllamaServiceError, VectorStoreError
from app.services.rag_chain import answer_question


# Cell 2: read the questions from the command line
def read_questions() -> list[str]:
    # Step 1: one or more questions, in quotes
    parser = argparse.ArgumentParser(description="Ask the FAQ a question (grounded answer).")
    parser.add_argument("questions", nargs="+", help="customer questions to try")

    # Step 2: read what was typed
    return parser.parse_args().questions


# Cell 3: print one answer and its sources
# Example output:
#   Q: How long does standard shipping take?
#   A: Standard shipping takes 3 to 5 business days inside the country.
#   Sources: faq/shipping-faq.md
async def show_answer(question: str) -> None:
    # Step 1: print the question
    print(f"\nQ: {question}")

    # Step 2: ask the RAG chain (retrieval, then the model if something matched)
    result = await answer_question(question)

    # Step 3: print the answer
    print(f"A: {result['answer']}")

    # Step 4: print the source files, or say there are none
    if result["sources"]:
        names = ", ".join(source["source_path"] for source in result["sources"])
        print(f"Sources: {names}")
    else:
        print("Sources: (none)")


# Cell 4: main
def main() -> int:
    # Step 1: read the questions
    questions = read_questions()

    # Step 2: run each one; known problems stop with a readable message
    try:
        for question in questions:
            asyncio.run(show_answer(question))
    except (ValueError, OllamaServiceError, VectorStoreError) as error:
        print(f"Stopped: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
