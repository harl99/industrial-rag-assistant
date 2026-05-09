from config import TOP_K_RESULTS
from ollama_client import generate_answer, generate_embedding
from vector_store import search_similar_chunks, get_collection_count


def format_retrieved_context(results: dict) -> str:
    """
    Formats retrieved ChromaDB results into readable context for the LLM.
    """
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    context_blocks = []

    for index, document in enumerate(documents):
        metadata = metadatas[index]
        distance = distances[index] if index < len(distances) else None

        source = metadata.get("source", "unknown")
        page = metadata.get("page", "unknown")
        chunk_index = metadata.get("chunk_index", "unknown")

        block = f"""
[Context {index + 1}]
Source: {source}
Page: {page}
Chunk: {chunk_index}
Distance: {distance}

{document}
"""
        context_blocks.append(block.strip())

    return "\n\n---\n\n".join(context_blocks)


def extract_retrieved_sources(results: dict) -> list[dict]:
    """
    Extracts structured source metadata from ChromaDB retrieval results.

    This allows the CLI and Streamlit app to display reliable citations
    directly from vector database metadata instead of depending only on
    the LLM's generated citation text.
    """
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    documents = results.get("documents", [[]])[0]

    sources = []

    for index, metadata in enumerate(metadatas):
        source = metadata.get("source", "unknown")
        page = metadata.get("page", "unknown")
        chunk_index = metadata.get("chunk_index", "unknown")
        distance = distances[index] if index < len(distances) else None
        preview = documents[index][:250] if index < len(documents) else ""

        sources.append(
            {
                "rank": index + 1,
                "source": source,
                "page": page,
                "chunk_index": chunk_index,
                "distance": distance,
                "preview": preview,
            }
        )

    return sources


def build_rag_prompt(question: str, context: str) -> str:
    """
    Builds the final prompt sent to the local LLM.
    """
    return f"""
You are an industrial technical assistant specialized in reliability-centered maintenance,
maintenance engineering, industrial equipment, technical manuals, and operational procedures.

You must answer the user's question using only the provided context.

Critical rules:
- Do not use outside knowledge.
- Do not invent procedures, specifications, safety instructions, page numbers, or sources.
- If the context does not contain enough information, say: "The provided documents do not contain enough information to answer that confidently."
- Always cite the source and page number from the retrieved context.
- Use this exact citation format when possible: (Source: filename.pdf, Page: X)
- Do not cite generic labels such as [Context 1], [Context 2], or [Context 3].
- Be concise, practical, and technically useful.
- Structure the answer for an engineer, technician, or maintenance planner.

Retrieved context:
{context}

User question:
{question}

Answer:
"""


def answer_question(question: str, top_k: int = TOP_K_RESULTS) -> dict:
    """
    Runs the complete RAG flow:
    - embeds the user question
    - retrieves similar chunks
    - builds prompt
    - generates answer
    """
    if get_collection_count() == 0:
        raise RuntimeError(
            "The vector database is empty. Run python src/ingest.py before asking questions."
        )

    question_embedding = generate_embedding(question)

    results = search_similar_chunks(
        query_embedding=question_embedding,
        n_results=top_k,
    )

    context = format_retrieved_context(results)
    retrieved_sources = extract_retrieved_sources(results)

    prompt = build_rag_prompt(question=question, context=context)
    answer = generate_answer(prompt)

    return {
        "question": question,
        "answer": answer,
        "context": context,
        "retrieved_sources": retrieved_sources,
        "raw_results": results,
    }


if __name__ == "__main__":
    test_question = "What is reliability-centered maintenance and why is it useful?"

    response = answer_question(test_question)

    print("\n--- QUESTION ---\n")
    print(response["question"])

    print("\n--- ANSWER ---\n")
    print(response["answer"])

    print("\n--- RETRIEVED SOURCES ---\n")
    for source in response["retrieved_sources"]:
        print(
            f"Rank {source['rank']} | "
            f"Source: {source['source']} | "
            f"Page: {source['page']} | "
            f"Chunk: {source['chunk_index']} | "
            f"Distance: {source['distance']}"
        )

    print("\n--- RETRIEVED CONTEXT ---\n")
    print(response["context"][:3000])
