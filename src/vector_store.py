import chromadb

from config import CHROMA_DB_DIR


COLLECTION_NAME = "industrial_documents"


def get_chroma_client():
    """
    Creates a persistent ChromaDB client.

    Persistent means the vector database is saved locally on disk,
    not only in memory.
    """
    CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    return client


def get_or_create_collection():
    """
    Gets or creates the ChromaDB collection used for industrial documents.
    """
    client = get_chroma_client()

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"description": "Technical industrial document chunks for local RAG"},
    )

    return collection


def add_chunks_to_collection(chunks: list[dict]) -> None:
    """
    Adds document chunks, embeddings, and metadata to ChromaDB.

    Each chunk dictionary must include:
        - id
        - text
        - embedding
        - source
        - page
        - chunk_index
    """
    if not chunks:
        print("No chunks to add.")
        return

    collection = get_or_create_collection()

    ids = [chunk["id"] for chunk in chunks]
    documents = [chunk["text"] for chunk in chunks]
    embeddings = [chunk["embedding"] for chunk in chunks]
    metadatas = [
        {
            "source": chunk["source"],
            "page": chunk["page"],
            "chunk_index": chunk["chunk_index"],
        }
        for chunk in chunks
    ]

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    print(f"Added {len(chunks)} chunks to ChromaDB.")


def search_similar_chunks(query_embedding: list[float], n_results: int = 5) -> dict:
    """
    Searches ChromaDB for chunks semantically similar to the query embedding.
    """
    collection = get_or_create_collection()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
    )

    return results


def get_collection_count() -> int:
    """
    Returns the number of stored chunks in the collection.
    """
    collection = get_or_create_collection()
    return collection.count()


if __name__ == "__main__":
    collection = get_or_create_collection()
    print("ChromaDB vector store initialized successfully.")
    print(f"Collection name: {collection.name}")
    print(f"Stored chunks: {collection.count()}")
