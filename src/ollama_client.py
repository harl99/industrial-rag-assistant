import requests

from config import OLLAMA_BASE_URL, GENERATION_MODEL, EMBEDDING_MODEL


def generate_answer(prompt: str) -> str:
    """
    Sends a prompt to the local Ollama generation model.

    Args:
        prompt: Full prompt including instructions, context, and user question.

    Returns:
        Generated text response from the local LLM.
    """
    url = f"{OLLAMA_BASE_URL}/api/generate"

    payload = {
        "model": GENERATION_MODEL,
        "prompt": prompt,
        "stream": False,
    }

    response = requests.post(url, json=payload, timeout=180)
    response.raise_for_status()

    return response.json()["response"]


def generate_embedding(text: str) -> list[float]:
    """
    Converts text into a numerical embedding using a local Ollama embedding model.

    Args:
        text: Input text to embed.

    Returns:
        Embedding vector as a list of floats.
    """
    url = f"{OLLAMA_BASE_URL}/api/embeddings"

    payload = {
        "model": EMBEDDING_MODEL,
        "prompt": text,
    }

    response = requests.post(url, json=payload, timeout=180)
    response.raise_for_status()

    return response.json()["embedding"]
