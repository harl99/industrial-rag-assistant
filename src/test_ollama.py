import requests


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "mistral"


def ask_ollama(prompt: str) -> str:
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
    }

    response = requests.post(OLLAMA_URL, json=payload, timeout=120)
    response.raise_for_status()

    data = response.json()
    return data["response"]


if __name__ == "__main__":
    prompt = """
    You are an AI engineering assistant.
    Explain Retrieval-Augmented Generation in one short paragraph.
    Do not explain Red Amber Green.
    """

    answer = ask_ollama(prompt)

    print("\n--- OLLAMA RESPONSE ---\n")
    print(answer)
