from pathlib import Path

import fitz


def extract_pages_from_pdf(pdf_path: str | Path) -> list[dict]:
    """
    Extracts text from each page of a PDF.

    Args:
        pdf_path: Path to the PDF file.

    Returns:
        List of dictionaries containing page number and extracted text.
    """
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    pages = []

    with fitz.open(pdf_path) as document:
        for page_index, page in enumerate(document, start=1):
            text = page.get_text()

            pages.append(
                {
                    "page": page_index,
                    "text": text.strip(),
                    "source": pdf_path.name,
                }
            )

    return pages


if __name__ == "__main__":
    print("PDF loader module created successfully.")
    print("Add a PDF to data/raw/ before testing extraction.")
