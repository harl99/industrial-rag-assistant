# Industrial RAG Assistant

A local AI assistant for technical industrial documents, reliability-centered maintenance manuals, operational procedures, and engineering documentation.

This project implements a complete Retrieval-Augmented Generation pipeline using local LLM inference, local embeddings, persistent vector storage, PDF ingestion, semantic search, and a Streamlit chat interface.

The system is designed as an internal AI tool for industrial or technical teams that need to query manuals and procedures without relying on paid cloud APIs.

---

## Demo

![Industrial RAG Assistant Demo](screenshots/app_demo.png)

---

## Project Summary

Industrial RAG Assistant allows users to ask natural language questions about technical PDFs.

Example questions:

    What is reliability-centered maintenance?
    What are condition-based maintenance tasks?
    What is age exploration in maintenance?
    Why can time-based maintenance be ineffective?

Instead of asking a language model directly, the system first retrieves relevant document chunks from a vector database and then sends those chunks to the LLM as grounded context.

This helps reduce hallucinations and makes answers traceable to source documents.

---

## Key Features

- Local LLM inference with Ollama
- Local embeddings with nomic-embed-text
- PDF ingestion with PyMuPDF
- Chunking with overlap
- Persistent vector database with ChromaDB
- Semantic search over technical manuals
- Retrieval-Augmented Generation pipeline
- Structured retrieved sources
- Streamlit chat interface
- Command-line interface
- Basic chat history
- Source, page, chunk, and distance visibility
- No paid API required

---

## Tech Stack

- Language: Python
- Local LLM runtime: Ollama
- Generation model: Mistral
- Embedding model: nomic-embed-text
- Vector database: ChromaDB
- PDF processing: PyMuPDF
- User interface: Streamlit
- HTTP client: Requests
- Version control: Git and GitHub

---

## Architecture

    Technical PDFs
        |
        v
    PDF Loader
        |
        v
    Text Extraction by Page
        |
        v
    Chunking with Overlap
        |
        v
    Local Embeddings via Ollama
        |
        v
    ChromaDB Persistent Vector Store
        |
        v
    User Question
        |
        v
    Question Embedding
        |
        v
    Semantic Search
        |
        v
    Retrieved Context + Metadata
        |
        v
    Prompt Construction
        |
        v
    Local LLM Answer
        |
        v
    CLI / Streamlit Interface

For a deeper technical explanation, see:

    architecture.md

---

## Repository Structure

    industrial-rag-assistant/
    |
    ├── app/
    │   └── streamlit_app.py          # Streamlit chat interface
    |
    ├── src/
    │   ├── ask.py                    # CLI question interface
    │   ├── chunker.py                # Text chunking logic
    │   ├── config.py                 # Project configuration
    │   ├── ingest.py                 # PDF ingestion pipeline
    │   ├── ollama_client.py          # Local Ollama API client
    │   ├── pdf_loader.py             # PDF text extraction
    │   ├── rag_pipeline.py           # Retrieval + prompt + generation
    │   ├── test_embeddings.py        # Embedding test script
    │   ├── test_ollama.py            # Local LLM test script
    │   └── vector_store.py           # ChromaDB vector store
    |
    ├── data/
    │   ├── raw/                      # Local PDFs, ignored by Git
    │   └── chroma_db/                # Local vector DB, ignored by Git
    |
    ├── screenshots/
    │   └── app_demo.png              # App screenshot
    |
    ├── tests/
    ├── architecture.md
    ├── requirements.txt
    ├── README.md
    └── .gitignore

---

## How It Works

### 1. Document Ingestion

PDF files are placed under:

    data/raw/

The ingestion pipeline extracts text page by page, chunks it, generates embeddings, and stores the results in ChromaDB.

Command:

    python src/ingest.py

Current test document:

    NASA Reliability-Centered Maintenance Guide for Facilities and Collateral Equipment

Current stored chunks:

    1272

---

### 2. Embeddings

Each text chunk is converted into a numerical vector using the local Ollama embedding model:

    nomic-embed-text

This allows semantic search across technical content.

---

### 3. Vector Search

When the user asks a question, the question is also embedded.

ChromaDB compares the question embedding against stored document embeddings and retrieves the most semantically similar chunks.

---

### 4. Context Injection

The retrieved chunks are inserted into a prompt together with the user question.

The LLM is instructed to answer only from the retrieved context and avoid inventing unsupported procedures, specifications, or safety instructions.

---

### 5. Local Answer Generation

The final answer is generated locally using:

    mistral

The app also displays structured retrieved sources, including:

- source file
- page number
- chunk index
- distance score
- text preview

---

## Installation

### 1. Clone the repository

    git clone https://github.com/YOUR_USERNAME/industrial-rag-assistant.git
    cd industrial-rag-assistant

Replace YOUR_USERNAME with your GitHub username.

---

### 2. Create and activate virtual environment

    python3 -m venv .venv
    source .venv/bin/activate

---

### 3. Install Python dependencies

    pip install -r requirements.txt

---

### 4. Install Ollama

Download and install Ollama from:

    https://ollama.com/download

Then verify:

    ollama --version

---

### 5. Download local models

    ollama pull mistral
    ollama pull nomic-embed-text

Verify:

    ollama list

Expected models:

    mistral
    nomic-embed-text

---

## Usage

### 1. Add a PDF

Place one or more PDFs inside:

    data/raw/

For demo purposes, this project was tested with NASA's Reliability-Centered Maintenance Guide.

---

### 2. Ingest documents

    python src/ingest.py

This will:

- read PDFs
- extract page text
- create chunks
- generate embeddings
- store vectors in ChromaDB

---

### 3. Ask questions from terminal

    python src/ask.py "What is reliability-centered maintenance?"

Show full retrieved context:

    python src/ask.py "What is age exploration in maintenance?" --show-context

Change number of retrieved chunks:

    python src/ask.py "What are condition-based maintenance tasks?" --top-k 7

---

### 4. Launch Streamlit app

    streamlit run app/streamlit_app.py

Open the local URL shown in terminal:

    http://localhost:8501

---

## Example CLI Output

    QUESTION
    What are condition-based maintenance tasks?

    ANSWER
    Condition-based maintenance tasks are tasks performed when conditions indicate they are needed...

    RETRIEVED SOURCES
    Rank 1 | Source: nasa-rcmguide.pdf | Page: 21 | Chunk: 3 | Distance: 194.78
    Rank 2 | Source: nasa-rcmguide.pdf | Page: 24 | Chunk: 0 | Distance: 215.37
    Rank 3 | Source: nasa-rcmguide.pdf | Page: 242 | Chunk: 4 | Distance: 216.64

---

## Skills Demonstrated

This project demonstrates practical skills in:

- AI Engineering
- Local LLM deployment
- Retrieval-Augmented Generation
- Embeddings
- Vector databases
- Semantic search
- PDF processing
- Prompt engineering
- ChromaDB
- Ollama
- Streamlit apps
- Git/GitHub workflow
- Industrial maintenance domain understanding
- Technical documentation systems

---

## Portfolio Relevance

This project is relevant for roles such as:

- AI Engineer Jr
- ML Engineer Jr
- Applied AI Engineer
- GenAI Engineer Jr
- Data / AI Engineer
- Industrial Analytics Engineer

It demonstrates how to build a grounded AI system over private technical documents using a modern RAG architecture.

---

## Current Limitations

- Scanned PDFs are not supported because OCR is not included.
- PDF tables are treated mostly as plain text.
- Duplicate ingestion prevention is not implemented yet.
- Document upload from the UI is not implemented yet.
- Retrieval evaluation metrics are not implemented yet.
- Citations inside the generated answer may vary, although retrieved sources are displayed structurally.

---

## Future Improvements

Planned or possible improvements:

- PDF upload from Streamlit
- Duplicate detection during ingestion
- Reset or rebuild vector database option
- Multiple document collections
- Improved chunking by headings and sections
- Hybrid search
- Reranking
- Retrieval quality evaluation
- Docker support
- Authentication for internal company deployment
- Exportable answer reports

---

## Local-First Design

This project intentionally avoids paid cloud APIs.

Benefits:

- lower cost
- local document privacy
- suitable for sensitive technical documentation
- realistic internal AI tool architecture
- strong demonstration of AI Engineering fundamentals

---

## Disclaimer

This project is for educational and portfolio purposes.

Generated answers should not be used as final safety, maintenance, or engineering instructions without review by qualified personnel and verification against official documentation.
