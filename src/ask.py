import argparse

from rag_pipeline import answer_question


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ask questions to the local industrial RAG assistant."
    )

    parser.add_argument(
        "question",
        type=str,
        help="Question to ask about the ingested technical documents.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of retrieved chunks to use as context.",
    )

    parser.add_argument(
        "--show-context",
        action="store_true",
        help="Show retrieved context used by the LLM.",
    )

    args = parser.parse_args()

    response = answer_question(question=args.question, top_k=args.top_k)

    print("\n" + "=" * 80)
    print("QUESTION")
    print("=" * 80)
    print(response["question"])

    print("\n" + "=" * 80)
    print("ANSWER")
    print("=" * 80)
    print(response["answer"].strip())

    print("\n" + "=" * 80)
    print("RETRIEVED SOURCES")
    print("=" * 80)

    for source in response.get("retrieved_sources", []):
        distance = source.get("distance")

        if isinstance(distance, float):
            distance_text = f"{distance:.2f}"
        else:
            distance_text = str(distance)

        print(
            f"Rank {source['rank']} | "
            f"Source: {source['source']} | "
            f"Page: {source['page']} | "
            f"Chunk: {source['chunk_index']} | "
            f"Distance: {distance_text}"
        )

    if args.show_context:
        print("\n" + "=" * 80)
        print("RETRIEVED CONTEXT")
        print("=" * 80)
        print(response["context"])


if __name__ == "__main__":
    main()
