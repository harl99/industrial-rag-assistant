# Industrial RAG Assistant — Technical Architecture

## 1. Project Overview

Industrial RAG Assistant is a local Retrieval-Augmented Generation system designed to answer questions about technical manuals, reliability-centered maintenance documents, industrial procedures, and operational documentation.

The system runs locally using:

- Ollama for local LLM inference
- Mistral as the local generation model
- nomic-embed-text as the local embedding model
- ChromaDB as the persistent vector database
- PyMuPDF for PDF text extraction
- Streamlit for the user interface

The project demonstrates a practical AI Engineering workflow for industrial and technical documentation.

---

## 2. High-Level Architecture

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

---

## 3. Core Components

### 3.1 PDF Loader

File:

src/pdf_loader.py

Responsibilities:

- opens PDF files with PyMuPDF
- extracts text page by page
- preserves source filename and page number
- prepares document text for chunking

This allows the system to trace answers back to document pages.

---

### 3.2 Text Chunker

File:

src/chunker.py

Responsibilities:

- splits long page text into smaller chunks
- uses overlap to preserve context between neighboring chunks
- prepares text for embedding and retrieval

Current configuration:

- CHUNK_SIZE = 900
- CHUNK_OVERLAP = 150

Chunking is required because embedding models and LLMs work better with controlled text segments instead of entire long documents.

---

### 3.3 Ollama Client

File:

src/ollama_client.py

Responsibilities:

- connects to the local Ollama API
- generates embeddings with nomic-embed-text
- generates answers with Mistral

Models:

- Generation model: mistral
- Embedding model: nomic-embed-text

This keeps inference local and avoids paid cloud APIs.

---

### 3.4 Vector Store

File:

src/vector_store.py

Responsibilities:

- creates a persistent ChromaDB client
- stores text chunks
- stores embeddings
- stores metadata such as source, page, and chunk index
- retrieves semantically similar chunks for user questions

The local vector database is stored in:

data/chroma_db/

This folder is ignored by Git because it is generated data.

---

### 3.5 PDF Ingestion Pipeline

File:

src/ingest.py

Responsibilities:

- finds PDFs in data/raw/
- extracts page text
- chunks each page
- generates local embeddings for each chunk
- stores chunks, embeddings, and metadata in ChromaDB

Current ingestion result:

- Source document: nasa-rcmguide.pdf
- Stored chunks: 1272

---

### 3.6 RAG Pipeline

File:

src/rag_pipeline.py

Responsibilities:

1. receive a user question
2. generate an embedding for the question
3. retrieve similar chunks from ChromaDB
4. format retrieved context
5. build a grounded prompt
6. generate an answer with the local LLM
7. return the answer, context, retrieved sources, and raw retrieval results

This is the core AI system.

---

### 3.7 Command Line Interface

File:

src/ask.py

Responsibilities:

- allows questions from terminal
- supports configurable top-k retrieval
- optionally displays full retrieved context
- always displays structured retrieved sources

Example:

python src/ask.py "What is reliability-centered maintenance?"

---

### 3.8 Streamlit Interface

File:

app/streamlit_app.py

Responsibilities:

- provides a chat-style user interface
- shows system status
- displays vector database chunk count
- displays generation and embedding models
- shows retrieved sources
- optionally shows full retrieved context
- maintains basic chat history

---

## 4. Retrieval-Augmented Generation Flow

When the user asks a question, the system does not send the entire PDF to the LLM.

Instead:

1. The question is converted into an embedding vector.
2. ChromaDB searches for semantically similar document chunks.
3. The top retrieved chunks are returned with metadata.
4. Those chunks are inserted into the prompt.
5. The local LLM answers using the retrieved context.
6. The app displays both the answer and the retrieved sources.

This improves factual grounding and reduces hallucination compared with asking the LLM directly.

---

## 5. Embeddings

An embedding is a numerical representation of text.

Example:

Text:
Hydraulic pump pressure drop during industrial operation.

Embedding:
[0.3727, 0.6869, -3.9236, ...]

Texts with similar meaning should have nearby vectors. This allows semantic search across technical documents even when the user does not use the exact same wording as the manual.

This project uses local embeddings through Ollama with:

nomic-embed-text

---

## 6. Vector Database

The vector database stores:

- unique chunk IDs
- text chunks
- embeddings
- source filename
- page number
- chunk index

ChromaDB allows the system to search by vector similarity instead of only keyword matching.

This is what enables the assistant to retrieve relevant technical context before generating an answer.

---

## 7. Source Transparency

The system displays structured retrieved sources separately from the LLM answer.

Each retrieved source includes:

- rank
- source file
- page number
- chunk index
- distance score
- text preview

This improves trust, makes the system easier to debug, and demonstrates a real RAG architecture.

---

## 8. Local vs Cloud Inference

This project uses local inference.

Benefits:

- no paid API required
- documents remain local
- suitable for private industrial documentation
- useful for demonstrating local AI deployment

Tradeoffs:

- smaller local models may be less capable than large cloud models
- local inference can be slower
- hardware resources matter
- retrieval quality and prompt design are critical

---

## 9. Current Limitations

Current limitations:

- PDF tables are treated mostly as plain text
- scanned PDFs are not supported because OCR is not included
- duplicate ingestion prevention is not implemented yet
- document upload from the UI is not implemented yet
- retrieval evaluation metrics are not implemented yet
- citations inside the LLM answer may vary, although retrieved sources are shown structurally

---

## 10. Future Improvements

Potential improvements:

- add PDF upload from Streamlit
- add duplicate detection during ingestion
- add reset or rebuild vector database option
- add retrieval quality evaluation
- support multiple document collections
- improve chunking by section headings
- add reranking
- add hybrid search
- add Docker support
- add authentication for internal company use
- export answers as reports

---

## 11. Portfolio Relevance

This project demonstrates skills relevant to:

- AI Engineer Jr
- ML Engineer Jr
- Applied AI Engineer
- GenAI Engineer Jr
- Data / AI Engineer
- Industrial Analytics Engineer

Main demonstrated skills:

- local LLM deployment
- RAG architecture
- semantic search
- vector databases
- embeddings
- PDF document processing
- prompt engineering
- Streamlit application development
- Git and GitHub workflow
- industrial domain framing
