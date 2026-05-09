import requests


OLLAMA_EMBEDDINGS_URL = "http://localhost:11434/api/embeddings"
EMBEDDING_MODEL = "nomic-embed-text"


def get_embedding(text: str) -> list[float]:
    payload = {
        "model": EMBEDDING_MODEL,
        "prompt": text,
    }

    response = requests.post(OLLAMA_EMBEDDINGS_URL, json=payload, timeout=120)
    response.raise_for_status()

    data = response.json()
    return data["embedding"]


if __name__ == "__main__":
    text = "Hydraulic pump pressure drop during industrial operation."

    embedding = get_embedding(text)

    print("\n--- EMBEDDING TEST ---\n")
    print(f"Text: {text}")
    print(f"Embedding dimensions: {len(embedding)}")
    print(f"First 10 values: {embedding[:10]}")
