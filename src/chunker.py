from config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """
    Splits long text into overlapping chunks.

    Args:
        text: Full document text.
        chunk_size: Maximum number of characters per chunk.
        overlap: Number of characters repeated between consecutive chunks.

    Returns:
        List of text chunks.
    """
    if not text or not text.strip():
        return []

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    cleaned_text = " ".join(text.split())

    chunks = []
    start = 0

    while start < len(cleaned_text):
        end = start + chunk_size
        chunk = cleaned_text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


if __name__ == "__main__":
    sample_text = """
    Hydraulic pumps are critical components in industrial operations.
    A pressure drop may indicate leakage, cavitation, filter blockage,
    worn seals, or insufficient fluid level. Maintenance teams should
    inspect the system safely before restarting equipment.
    """ * 20

    chunks = chunk_text(sample_text)

    print(f"Total chunks: {len(chunks)}")
    print("\n--- FIRST CHUNK ---\n")
    print(chunks[0])
