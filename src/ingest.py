from pathlib import Path

from chunker import chunk_text
from config import RAW_DATA_DIR
from ollama_client import generate_embedding
from pdf_loader import extract_pages_from_pdf
from vector_store import add_chunks_to_collection, get_collection_count


def build_chunk_id(source: str, page: int, chunk_index: int) -> str:
    """
    Creates a stable unique ID for each chunk.

    Example:
        pump_manual.pdf-page-3-chunk-2
    """
    safe_source = source.replace(" ", "_")
    return f"{safe_source}-page-{page}-chunk-{chunk_index}"


def process_pdf(pdf_path: Path) -> list[dict]:
    """
    Processes one PDF:
    - extracts page text
    - chunks each page
    - generates embeddings
    - prepares records for ChromaDB
    """
    print(f"\nProcessing PDF: {pdf_path.name}")

    pages = extract_pages_from_pdf(pdf_path)
    processed_chunks = []

    for page in pages:
        page_number = page["page"]
        source = page["source"]
        text = page["text"]

        if not text.strip():
            print(f"Skipping empty page {page_number}")
            continue

        chunks = chunk_text(text)

        print(f"Page {page_number}: {len(chunks)} chunks")

        for chunk_index, chunk in enumerate(chunks):
            chunk_id = build_chunk_id(source, page_number, chunk_index)

            embedding = generate_embedding(chunk)

            processed_chunks.append(
                {
                    "id": chunk_id,
                    "text": chunk,
                    "embedding": embedding,
                    "source": source,
                    "page": page_number,
                    "chunk_index": chunk_index,
                }
            )

    return processed_chunks


def ingest_all_pdfs() -> None:
    """
    Finds all PDFs in data/raw and stores their chunks in ChromaDB.
    """
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(RAW_DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in: {RAW_DATA_DIR}")
        print("Add one or more PDF files to data/raw/ and run this script again.")
        return

    print(f"Found {len(pdf_files)} PDF file(s).")

    all_chunks = []

    for pdf_path in pdf_files:
        pdf_chunks = process_pdf(pdf_path)
        all_chunks.extend(pdf_chunks)

    print(f"\nTotal chunks prepared: {len(all_chunks)}")

    if all_chunks:
        add_chunks_to_collection(all_chunks)

    print(f"Total chunks stored in ChromaDB: {get_collection_count()}")


if __name__ == "__main__":
    ingest_all_pdfs()
