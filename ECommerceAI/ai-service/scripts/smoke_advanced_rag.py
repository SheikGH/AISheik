"""
Live smoke checks for Advanced RAG (#1 validation).

Run from ai-service/:
  python -m scripts.smoke_advanced_rag
"""

# Cell 1: imports
import asyncio

from app.services.rag_chain import answer_question
from app.services.retrieval_service import retrieve_relevant_chunks

QUESTIONS = [
    "How long does standard shipping take?",
    "hey, how long will my package take to arrive??",
    "Forgot Password link not working — where is it?",
    "Do you deliver pizza with express shipping?",
    "Do you sell tickets to the moon?",
    "How do I track my order and how do I start a return?",
]


def brief(matches: list[dict]) -> list[tuple]:
    return [
        (
            match.get("source"),
            round(float(match.get("score", 0)), 3),
            match.get("bm25_score"),
        )
        for match in matches
    ]


async def show_one(question: str) -> None:
    # Step 1: baseline retrieval
    baseline = await retrieve_relevant_chunks(
        question,
        use_hybrid=False,
        use_rerank=False,
        rewrite_query=False,
        top_k=4,
    )

    # Step 2: advanced retrieval
    advanced = await retrieve_relevant_chunks(
        question,
        use_hybrid=True,
        use_rerank=True,
        rewrite_query=True,
        top_k=4,
    )

    # Step 3: advanced grounded answer
    answer = await answer_question(
        question,
        use_hybrid=True,
        use_rerank=True,
        rewrite_query=True,
    )

    print(f"\nQ: {question}")
    print(f"  baseline sources: {brief(baseline)}")
    print(f"  advanced sources: {brief(advanced)}")
    print(
        "  advanced answer found=",
        answer["found"],
        "|",
        answer["answer"][:140].replace("\n", " "),
    )


async def main() -> None:
    for question in QUESTIONS:
        await show_one(question)


if __name__ == "__main__":
    asyncio.run(main())
